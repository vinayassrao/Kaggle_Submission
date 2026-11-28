"""v35 Fold-0 GPU pilots (run with E:\\envs\\kaggle\\Scripts\\python.exe) in Kaggle folder.
Tests 3 genuinely distinct model candidates on Fold 0 of StratifiedKFold(5, seed=42):
  1) GLM-boost CatBoost GPU (depth 4 & depth 6, baseline=GLM log-odds, all 73 keys + native categoricals)
  2) GLM-boost XGBoost GPU (tree73, depth 2 m=20 & lossguide 4-leaf m=100)
  3) TabM_D_Classifier (BatchEnsemble NN with PWL embeddings, 73 TE logits + glm_logit + raw + cents + cats)
Evaluates solo Fold-0 AUC, Spearman correlation with v34_stack_oof, and Fold-0 blend delta over v34_stack_oof.
"""
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import catboost as cb
import numpy as np
import pandas as pd
import xgboost as xgb
from pytabkit import TabM_D_Classifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from common import CATS, FLAGS, NUMS, OOF_DIR, load, raw_features
from fe_keys import FLOATS, build_key_store, encode_keys, glm_base_matrix, safe_logit

t0 = time.time()
train, test, y = load()
n = len(train)
raw_tr, raw_te = raw_features(train, test)
raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
gbase = glm_base_matrix(train, test)
v34_oof = np.load(os.path.join(OOF_DIR, "v34_stack_oof.npy"))

tr, va = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))[0]
base_v34_f0 = roc_auc_score(y[va], v34_oof[va])
print(f"Fold 0 reference: v34_stack_oof = {base_v34_f0:.5f}", flush=True)


def prep(smooth, teseed):
    Ea, Eb, _ = encode_keys(kmat, ncat, y, n, tr, va, smooth=smooth, teseed=teseed)
    sc = StandardScaler().fit(safe_logit(Ea))
    Xa_g = np.hstack([sc.transform(safe_logit(Ea)), gbase[tr]])
    Xb_g = np.hstack([sc.transform(safe_logit(Eb)), gbase[va]])
    m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa_g, y[tr])
    ga, gb = m.decision_function(Xa_g), m.decision_function(Xb_g)
    return Ea, Eb, ga, gb


def tree_df(rows, E):
    df = raw_all.iloc[rows].reset_index(drop=True)
    extra = pd.DataFrame({
        **{f"cents_{c}": cents[rows, j] for j, c in enumerate(FLOATS)},
        **{f"te_{knames[j]}": E[:, j] for j in range(73)},
        **{f"cnt_{knames[j]}": kcnt[rows, j] for j in range(73)},
    })
    return pd.concat([df, extra], axis=1)


def report(name, p_va, dt):
    auc = roc_auc_score(y[va], p_va)
    sp = pd.Series(p_va).corr(pd.Series(v34_oof[va]), method="spearman")
    r_new = pd.Series(p_va).rank(pct=True).to_numpy()
    r_v34 = pd.Series(v34_oof[va]).rank(pct=True).to_numpy()
    best_w, best_b = 0.0, base_v34_f0
    for w in (0.02, 0.05, 0.10, 0.15, 0.20):
        b = roc_auc_score(y[va], (1 - w) * r_v34 + w * r_new)
        if b > best_b:
            best_b, best_w = b, w
    print(f"  {name:24s} | AUC {auc:.5f} | corr_v34 {sp:.4f} | best_blend (w={best_w:.2f}) {best_b:.5f} ({best_b - base_v34_f0:+.6f}) | {dt:.0f}s", flush=True)


Ea20, Eb20, ga20, gb20 = prep(20.0, 0)
Ea100, Eb100, ga100, gb100 = prep(100.0, 2)
print(f"TE + GLM ready in {time.time() - t0:.1f}s (GLM m20={roc_auc_score(y[va], gb20):.5f}, m100={roc_auc_score(y[va], gb100):.5f})", flush=True)

# ---- 1. XGBoost GPU (tree73) ----
Xa20, Xb20 = tree_df(tr, Ea20), tree_df(va, Eb20)
Xa100, Xb100 = tree_df(tr, Ea100), tree_df(va, Eb100)

t1 = time.time()
xm1 = xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc", learning_rate=0.02, max_depth=2,
                        min_child_weight=20, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
                        tree_method="hist", device="cuda", enable_categorical=True, max_cat_to_onehot=16,
                        n_estimators=30000, early_stopping_rounds=300, random_state=42)
xm1.fit(Xa20, y[tr], base_margin=ga20, eval_set=[(Xb20, y[va])], base_margin_eval_set=[gb20], verbose=False)
px1 = expit(xm1.predict(Xb20, output_margin=True, base_margin=gb20, iteration_range=(0, xm1.best_iteration + 1)))
report(f"xgb_gpu_d2_m20 ({xm1.best_iteration+1})", px1, time.time() - t1)

t1 = time.time()
xm2 = xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc", learning_rate=0.02, grow_policy="lossguide",
                        max_depth=0, max_leaves=4, min_child_weight=20, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
                        tree_method="hist", device="cuda", enable_categorical=True, max_cat_to_onehot=16,
                        n_estimators=30000, early_stopping_rounds=300, random_state=2026)
xm2.fit(Xa100, y[tr], base_margin=ga100, eval_set=[(Xb100, y[va])], base_margin_eval_set=[gb100], verbose=False)
px2 = expit(xm2.predict(Xb100, output_margin=True, base_margin=gb100, iteration_range=(0, xm2.best_iteration + 1)))
report(f"xgb_gpu_lg4_m100 ({xm2.best_iteration+1})", px2, time.time() - t1)
report("xgb_gpu_2seed", 0.5 * (px1 + px2), 0)

# ---- 2. CatBoost GPU (baseline = GLM log-odds, tree73) ----
for df in (Xa20, Xb20, Xa100, Xb100):
    for c in CATS:
        df[c] = df[c].astype(str)

for depth, Xa, Xb, ga, gb, tag in [
    (4, Xa20, Xb20, ga20, gb20, "cb_gpu_d4_m20"),
    (4, Xa100, Xb100, ga100, gb100, "cb_gpu_d4_m100"),
    (6, Xa100, Xb100, ga100, gb100, "cb_gpu_d6_m100"),
]:
    t1 = time.time()
    ptr = cb.Pool(Xa, y[tr], cat_features=CATS, baseline=ga)
    pva = cb.Pool(Xb, y[va], cat_features=CATS, baseline=gb)
    cm = cb.CatBoostClassifier(iterations=15000, learning_rate=0.03, depth=depth, l2_leaf_reg=10.0,
                               eval_metric="AUC", od_type="Iter", od_wait=400, task_type="GPU",
                               random_seed=42, verbose=False)
    cm.fit(ptr, eval_set=pva, use_best_model=True)
    pc = cm.predict_proba(pva)[:, 1]
    report(f"{tag} ({cm.get_best_iteration()})", pc, time.time() - t1)

# ---- 3. TabM_D_Classifier (BatchEnsemble NN with 73 TE logits + glm_logit + raw + cents + cats) ----
t1 = time.time()
full_raw = pd.concat([train, test], ignore_index=True)
X_tabm = full_raw[NUMS].astype(np.float32).copy()
for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn"):
    X_tabm[f"log_{c}"] = np.log1p(X_tabm[c].clip(lower=0))
cat_cols = []
for c in CATS + FLAGS:
    X_tabm[f"cat_{c}"] = full_raw[c].astype(str); cat_cols.append(f"cat_{c}")
for c in FLOATS:
    X_tabm[f"cents_{c}"] = (np.rint(full_raw[c].to_numpy() * 100).astype(np.int64) % 100).astype(str); cat_cols.append(f"cents_{c}")
for c in cat_cols:
    X_tabm[c] = X_tabm[c].astype("category")

Xtm_tr = X_tabm.iloc[tr].reset_index(drop=True)
Xtm_va = X_tabm.iloc[va].reset_index(drop=True)
# Add leak-free 73 TE logits (average m20 & m100) + glm_logit
te_tr_z = 0.5 * (safe_logit(Ea20) + safe_logit(Ea100))
te_va_z = 0.5 * (safe_logit(Eb20) + safe_logit(Eb100))
for j, nm in enumerate(knames):
    Xtm_tr[f"tez_{nm}"] = te_tr_z[:, j].astype(np.float32)
    Xtm_va[f"tez_{nm}"] = te_va_z[:, j].astype(np.float32)
Xtm_tr["glm_z"] = (0.5 * (ga20 + ga100)).astype(np.float32)
Xtm_va["glm_z"] = (0.5 * (gb20 + gb100)).astype(np.float32)

fit_i, ho_i = train_test_split(np.arange(len(tr)), test_size=0.05, stratify=y[tr], random_state=42)
tabm = TabM_D_Classifier(device="cuda", random_state=42, batch_size=2048, n_epochs=25, patience=6,
                         allow_amp=True, val_metric_name="1-auc_ovr", verbosity=0)
tabm.fit(Xtm_tr.iloc[fit_i], y[tr][fit_i], X_val=Xtm_tr.iloc[ho_i], y_val=y[tr][ho_i], cat_col_names=cat_cols)
ptm = tabm.predict_proba(Xtm_va)[:, 1]
report("tabm_with_te73", ptm, time.time() - t1)
