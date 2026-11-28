"""Fast (<25s) comprehensive forensics on Split-43 Fold-0 residuals of v49_stack."""
import itertools
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import FLAGS, OOF_DIR, load, raw_features
from fe_keys import build_key_store, rank_logit

t0 = time.time()
train, test, y = load()
n = len(y)
X_raw, _ = raw_features(train, test)
r_oof = np.load(os.path.join(OOF_DIR, "v49_stack_oof.npy"))
bm = rank_logit(r_oof)

tr, va = list(StratifiedKFold(5, shuffle=True, random_state=43).split(np.zeros(n), y))[0]
p_va_lin = 1.0 / (1.0 + np.exp(-LogisticRegression(C=0.1).fit(bm[tr, None], y[tr]).decision_function(bm[va, None])))
p_bm_logit = LogisticRegression(C=0.1).fit(bm[tr, None], y[tr]).decision_function(bm[va, None])
base_auc = roc_auc_score(y[va], p_bm_logit)
va_res = y[va] - p_va_lin
print(f"Split43 Fold 0 v49 base AUC = {base_auc:.6f}", flush=True)

# 1. Cross-feature reconstruction residuals (strict inner-CV for tr, tr-fit for va)
inner = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(tr)), y[tr]))
rec_tr = []
rec_va = []
rec_names = []
for target_col in ("merchant_risk_score", "velocity_score", "hours_since_last_txn", "amount_usd", "customer_age"):
    feats = [c for c in X_raw.columns if c != target_col]
    y_col = train[target_col].to_numpy(np.float32)
    oof_rec = np.zeros(len(tr), np.float32)
    for itr, iva in inner:
        d_itr = xgb.DMatrix(X_raw.iloc[tr[itr]][feats], label=y_col[tr[itr]], enable_categorical=True)
        d_iva = xgb.DMatrix(X_raw.iloc[tr[iva]][feats], enable_categorical=True)
        b = xgb.train({"tree_method": "hist", "device": "cuda", "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "seed": 42}, d_itr, num_boost_round=200)
        oof_rec[iva] = y_col[tr[iva]] - b.predict(d_iva)
    d_full_tr = xgb.DMatrix(X_raw.iloc[tr][feats], label=y_col[tr], enable_categorical=True)
    d_va = xgb.DMatrix(X_raw.iloc[va][feats], enable_categorical=True)
    b_full = xgb.train({"tree_method": "hist", "device": "cuda", "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "seed": 42}, d_full_tr, num_boost_round=200)
    va_rec = y_col[va] - b_full.predict(d_va)
    rec_tr.extend([oof_rec, np.abs(oof_rec)])
    rec_va.extend([va_rec, np.abs(va_rec)])
    rec_names.extend([f"rec_{target_col}", f"absrec_{target_col}"])
    print(f"  rec_{target_col:20s}: corr_v49res={np.corrcoef(va_res, va_rec)[0, 1]:+.5f} | corr_abs={np.corrcoef(va_res, np.abs(va_rec))[0, 1]:+.5f}", flush=True)

# 2. Fast scan ALL 60 fe_keys + progressive prefix p3/p4 + ALL C(24,2)=276 raw pairs + cents pairs
knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
# Check all 73 existing keys + progressive prefixes + 276 pairs against va_res!
# Build extra key matrix on 699,960 rows: pairs of kmat[:, :24]
k_tr = kmat[:n, :24]
best_pairs = []
for i, j in itertools.combinations(range(24), 2):
    code = k_tr[:, i].astype(np.int64) * int(ncat[j]) + k_tr[:, j].astype(np.int64)
    nl = int(ncat[i] * ncat[j])
    s_tr = np.bincount(code[tr], weights=y[tr], minlength=nl)
    c_tr = np.bincount(code[tr], minlength=nl)
    p = np.clip((s_tr[code[va]] + 100 * y[tr].mean()) / (c_tr[code[va]] + 100), 1e-6, 1 - 1e-6)
    te_va = np.log(p / (1 - p))
    cr = float(np.corrcoef(va_res, te_va)[0, 1])
    best_pairs.append((abs(cr), cr, f"{knames[i]}__x__{knames[j]}", i, j, te_va))
best_pairs.sort(reverse=True, key=lambda x: x[0])
print("\nTop 15 raw 2-way pairs by |corr(y - p_v49, pair_te)|:")
for _, cr, nm, *_ in best_pairs[:15]:
    print(f"  {nm:52s} corr_res={cr:+.6f}")

# Check ALL 36x24 and 6x6 cents pairs quickly
print("\nScanning cents pairs (C(6,2)=15):")
cents_i = np.rint(cents[:n]).astype(np.int64)
for i, j in itertools.combinations(range(6), 2):
    code = cents_i[:, i] * 100 + cents_i[:, j]
    s_tr = np.bincount(code[tr], weights=y[tr], minlength=10000)
    c_tr = np.bincount(code[tr], minlength=10000)
    p = np.clip((s_tr[code[va]] + 100 * y[tr].mean()) / (c_tr[code[va]] + 100), 1e-6, 1 - 1e-6)
    cr = float(np.corrcoef(va_res, np.log(p / (1 - p)))[0, 1])
    if abs(cr) > 0.002:
        print(f"  cents_{i}x{j}: corr_res={cr:+.6f}")

# 3. Test LogReg(bm + Top15 pairs) & GPU XGB(bm + Top15 pairs + rec_res + raw) on Split43 Fold 0
top15 = best_pairs[:15]
M_tr = np.zeros((len(tr), len(top15)), np.float32)
M_va = np.column_stack([x[5] for x in top15]).astype(np.float32)
for p_idx, (_, _, _, i, j, _) in enumerate(top15):
    code = k_tr[:, i].astype(np.int64) * int(ncat[j]) + k_tr[:, j].astype(np.int64)
    nl = int(ncat[i] * ncat[j])
    for itr, iva in inner:
        ipr = float(y[tr[itr]].mean())
        st = np.bincount(code[tr[itr]], weights=y[tr[itr]], minlength=nl)
        ct = np.bincount(code[tr[itr]], minlength=nl)
        rt = np.clip((st[code[tr[iva]]] + 100 * ipr) / (ct[code[tr[iva]]] + 100), 1e-6, 1 - 1e-6)
        M_tr[iva, p_idx] = np.log(rt / (1 - rt))

p_pairs = LogisticRegression(C=0.01).fit(np.column_stack([bm[tr], M_tr]), y[tr]).decision_function(np.column_stack([bm[va], M_va]))
print(f"\nFold 0 LogReg(bm)={base_auc:.6f} -> +Top15_pairs={roc_auc_score(y[va], p_pairs):.6f} (delta={roc_auc_score(y[va], p_pairs)-base_auc:+.6f})")

# Combine rec_res + raw + Top15 in gentle residual XGB over bm
df_tr = pd.concat([
    X_raw.iloc[tr].reset_index(drop=True),
    pd.DataFrame(np.column_stack(rec_tr), columns=rec_names),
    pd.DataFrame(M_tr, columns=[x[2] for x in top15]),
], axis=1)
df_va = pd.concat([
    X_raw.iloc[va].reset_index(drop=True),
    pd.DataFrame(np.column_stack(rec_va), columns=rec_names),
    pd.DataFrame(M_va, columns=[x[2] for x in top15]),
], axis=1)
dtr = xgb.DMatrix(df_tr, label=y[tr], base_margin=bm[tr], enable_categorical=True)
dva = xgb.DMatrix(df_va, label=y[va], base_margin=bm[va], enable_categorical=True)
bst = xgb.train({"tree_method": "hist", "device": "cuda", "max_depth": 2, "learning_rate": 0.02, "min_child_weight": 200, "reg_lambda": 25.0, "subsample": 0.7, "colsample_bytree": 0.5, "eval_metric": "auc"}, dtr, num_boost_round=500, evals=[(dva, "va")], early_stopping_rounds=50, verbose_eval=False)
pr_xgb = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1), output_margin=True)
print(f"Fold 0 XGB_res(raw + rec_res + Top15_pairs, d=2, trees={bst.best_iteration + 1})={roc_auc_score(y[va], pr_xgb):.6f} (delta={roc_auc_score(y[va], pr_xgb)-base_auc:+.6f})")

# 4. Z4 zero-fraud scan outside Z1-Z3
mrs, vel = train["merchant_risk_score"].to_numpy(), train["velocity_score"].to_numpy()
f8 = train[FLAGS].sum(1).to_numpy() + (train["cvv_retry_count"].to_numpy() > 0).astype(int) + (train["prior_disputes"].to_numpy() > 0).astype(int)
z3_tr = (mrs[tr] < mrs[tr][y[tr] == 1].min()) | ((vel[tr] <= 4.1) & (mrs[tr] <= 20.0)) | ((f8[tr] == 0) & (vel[tr] <= 4.1) & (mrs[tr] < min(30.0, float(mrs[tr][(f8[tr] == 0) & (vel[tr] <= 4.1) & (y[tr] == 1)].min() - 4.0))))
z3_va = (mrs[va] < mrs[tr][y[tr] == 1].min()) | ((vel[va] <= 4.1) & (mrs[va] <= 20.0)) | ((f8[va] == 0) & (vel[va] <= 4.1) & (mrs[va] < min(30.0, float(mrs[tr][(f8[tr] == 0) & (vel[tr] <= 4.1) & (y[tr] == 1)].min() - 4.0))))
print(f"\nZ1-Z3 coverage: tr={z3_tr.sum()} (fr={y[tr][z3_tr].sum()}), va={z3_va.sum()} (fr={y[va][z3_va].sum()})")
use_cols = ["merchant_risk_score", "velocity_score", "customer_age", "hours_since_last_txn", "amount_usd", "txn_count_last_24h", "card_age_months"]
print("\n=== SYSTEMATIC Z4 ZERO-FRAUD SCAN ON TR (OUTSIDE Z1-Z3) ===")
# 1D tails on tr not covered by Z1-Z3
for c in use_cols:
    vals = train[c].to_numpy()
    mn = vals[tr][y[tr] == 1].min()
    mx = vals[tr][y[tr] == 1].max()
    m_lo = (~z3_tr) & (vals[tr] < mn)
    m_hi = (~z3_tr) & (vals[tr] > mx)
    if m_lo.sum() > 20:
        v_lo = (~z3_va) & (vals[va] < mn)
        print(f"  1D {c:22s} < {mn:.3f}: tr={m_lo.sum()} (fr=0) | va={v_lo.sum()} fr={y[va][v_lo].sum()}")
    if m_hi.sum() > 20:
        v_hi = (~z3_va) & (vals[va] > mx)
        print(f"  1D {c:22s} > {mx:.3f}: tr={m_hi.sum()} (fr=0) | va={v_hi.sum()} fr={y[va][v_hi].sum()}")

# Conditional zero-fraud thresholds given f8 == 0
for c in ("velocity_score", "amount_usd", "customer_age", "hours_since_last_txn", "distance_from_home_km"):
    vals = train[c].to_numpy()
    mn = vals[tr][(f8[tr] == 0) & (y[tr] == 1)].min()
    m_lo = (~z3_tr) & (f8[tr] == 0) & (vals[tr] < mn)
    if m_lo.sum() >= 50:
        v_lo = (~z3_va) & (f8[va] == 0) & (vals[va] < mn)
        print(f"  f8==0 & {c:20s} < {mn:.3f}: tr={m_lo.sum()} (fr=0) | va={v_lo.sum()} fr={y[va][v_lo].sum()}")

# Check auth_method / channel / merchant_category x low mrs / low vel zero-fraud cells
for cat_c in ("auth_method", "channel", "merchant_category", "card_type", "device_type"):
    for lvl in train[cat_c].unique():
        sub = (train[cat_c].iloc[tr].to_numpy() == lvl) & (f8[tr] == 0)
        if sub.sum() > 500:
            mn_m = mrs[tr][sub & (y[tr] == 1)].min()
            m_tr_c = (~z3_tr) & sub & (mrs[tr] < mn_m)
            if m_tr_c.sum() >= 200:
                m_va_c = (~z3_va) & (train[cat_c].iloc[va].to_numpy() == lvl) & (f8[va] == 0) & (mrs[va] < mn_m)
                print(f"  {cat_c}={lvl} & f8==0 & mrs < {mn_m:.1f}: tr={m_tr_c.sum()} | va={m_va_c.sum()} fr={y[va][m_va_c].sum()}")

print(f"Done in {time.time() - t0:.1f}s")
