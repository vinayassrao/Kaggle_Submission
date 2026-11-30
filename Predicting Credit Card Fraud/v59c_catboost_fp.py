"""v59c - CatBoost GPU (depth 6, no target statistics: every categorical one-hot) on raw features plus the
20k generator rule / fingerprint features of v50, with the 20k original appended to training at weight 0.5.

Leakage control:
  - generator features for train/test are fitted on the full 20k original (external data, no train labels);
    for the appended original rows they are cross-fitted (5-fold inside the original), so those rows never
    see a feature fitted on their own label;
  - early stopping uses an inner 10% split of the outer training fold, never the validation fold.
Folds: StratifiedKFold(5, shuffle, 42), the native folds of our other 5-fold members.
Usage:
  python v59c_catboost_fp.py pilot   # fold 0 only + stack gate on the fold-0 rows
  python v59c_catboost_fp.py full    # all 5 folds (resumes from checkpoints) + full refit test prediction
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CATS, DATA, FLAGS, NUMS, OOF_DIR, SUB_DIR, TARGET, load, log_result
from gate import zones

NAME = "v59c_catboost_fp"
ORIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orig_20k", "credit_card_fraud_2026.csv")
W_ORIG = 0.5
CB_P = dict(task_type="GPU", devices="0", depth=6, learning_rate=0.05, iterations=6000, l2_leaf_reg=5.0,
            one_hot_max_size=255, border_count=254, eval_metric="AUC", od_type="Iter", od_wait=300,
            random_seed=59, verbose=0)


def gen_feats(orig_fit, frame, full_ref):
    """Generator features of v50 for `frame`, with the rule / lookup rates fitted on `orig_fit` only.
    `full_ref` (train + test) supplies the value counts and group means, as in v50."""
    def mk(df):
        out = df[CATS + FLAGS + NUMS].copy()
        hr = df["time_of_day_hour"].to_numpy(int); hrs = df["hours_since_last_txn"].to_numpy(float)
        out["night_1_5"] = ((hr >= 1) & (hr <= 5)).astype(float)
        out["hrs_lt_1"] = (hrs < 1.0).astype(float)
        return out
    yo = orig_fit["is_fraud"].to_numpy()
    Xo = mk(orig_fit)
    num_c = [c for c in Xo.columns if c not in CATS]
    pre = ColumnTransformer([("n", StandardScaler(), num_c), ("c", OneHotEncoder(handle_unknown="ignore"), CATS)])
    lr = LogisticRegression(C=0.5, max_iter=1000).fit(pre.fit_transform(Xo), yo)
    fp = {"orig_logit": lr.decision_function(pre.transform(mk(frame))).astype(np.float32)}
    prior = float(yo.mean())
    for c in ["account_balance_usd", "merchant_risk_score", "velocity_score", "customer_age"] + CATS + FLAGS:
        m = orig_fit.groupby(orig_fit[c].astype(str))["is_fraud"].agg(["sum", "size"])
        rate = (m["sum"] + 20.0 * prior) / (m["size"] + 20.0)
        fp[f"orig_te_{c}"] = frame[c].astype(str).map(rate).fillna(prior).to_numpy(np.float32)
    for c in ("merchant_risk_score", "velocity_score", "hours_since_last_txn", "amount_usd", "distance_from_home_km"):
        fp[f"d1_{c}"] = (np.floor(frame[c].to_numpy(np.float64) * 10 + 1e-6) % 10).astype(np.int32)
    vc = full_ref["account_balance_usd"].value_counts()
    fp["full_bal_cnt"] = np.log1p(frame["account_balance_usd"].map(vc).fillna(0).to_numpy(np.float32))
    for gcols in [["merchant_category"], ["merchant_category", "auth_method"], ["channel", "device_type"]]:
        for ncol in ["merchant_risk_score", "amount_usd", "velocity_score"]:
            mu = full_ref.groupby(gcols, observed=True)[ncol].mean().rename("mu").reset_index()
            m = frame[gcols].merge(mu, on=gcols, how="left")["mu"].to_numpy(np.float32)
            fp[f"{ncol}_diff_{'_'.join(gcols)}"] = frame[ncol].to_numpy(np.float32) - m
    return pd.DataFrame(fp)


def build_all(train, test):
    orig = pd.read_csv(ORIG_PATH)
    orig = orig[orig["is_fraud"].notna()].reset_index(drop=True)
    orig["is_fraud"] = orig["is_fraud"].astype(int)
    orig[FLAGS] = orig[FLAGS].astype(int)
    full = pd.concat([train, test], ignore_index=True)
    fp_full = gen_feats(orig, full, full)
    fp_orig = pd.DataFrame(index=range(len(orig)), columns=fp_full.columns, dtype=np.float32)
    for tr_o, va_o in StratifiedKFold(5, shuffle=True, random_state=7).split(orig, orig["is_fraud"]):
        f = gen_feats(orig.iloc[tr_o].reset_index(drop=True), orig.iloc[va_o].reset_index(drop=True), full)
        fp_orig.iloc[va_o] = f.to_numpy(np.float32)
    cols = NUMS + FLAGS + CATS
    X_full = pd.concat([full[cols].reset_index(drop=True), fp_full], axis=1)
    X_orig = pd.concat([orig[cols].reset_index(drop=True), fp_orig.astype(np.float32)], axis=1)
    cat_cols = CATS + [c for c in fp_full.columns if c.startswith("d1_")]
    for X in (X_full, X_orig):
        for c in cat_cols:
            X[c] = X[c].astype(int).astype(str) if c.startswith("d1_") else X[c].astype(str)
    return X_full, X_orig, orig["is_fraud"].to_numpy(), cat_cols


def fit_fold(X_tr, y_tr, X_orig, y_orig, cat_cols, seed):
    a, b = train_test_split(np.arange(len(y_tr)), test_size=0.10, stratify=y_tr, random_state=seed)
    Xa = pd.concat([X_tr.iloc[a], X_orig], ignore_index=True)
    ya = np.concatenate([y_tr[a], y_orig])
    wa = np.concatenate([np.ones(len(a)), np.full(len(y_orig), W_ORIG)])
    m = CatBoostClassifier(**CB_P)
    m.fit(Pool(Xa, ya, cat_features=cat_cols, weight=wa),
          eval_set=Pool(X_tr.iloc[b], y_tr[b], cat_features=cat_cols), use_best_model=True)
    return m


def pilot_gate(y, train, oof0, va0):
    """Stack AUC on the fold-0 rows, split-0 (seed 43) 5-fold LogReg C=0.01, with vs without the new member."""
    from v59_meta_search import build_pool
    from v52_wide_fp import load_local_member  # noqa: F401  (pool builder uses it)
    from fe_keys import rank_logit
    names, Z = build_pool(y)
    Zs = Z[va0].astype(np.float64); ys = y[va0]
    z = rank_logit(oof0); z = (z - z.mean()) / (z.std() + 1e-12)
    zz = zones(train, FLAGS)[va0]
    r01 = lambda v: (rankdata(v) - 1) / (len(v) - 1)
    out = {}
    for lbl, M in (("without", Zs), ("with", np.hstack([Zs, z[:, None]]))):
        o = np.zeros(len(ys))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=43).split(np.zeros(len(ys)), ys):
            o[va] = r01(LogisticRegression(C=0.01, solver="newton-cholesky", max_iter=200).fit(M[tr], ys[tr]).decision_function(M[va]))
        o[zz] -= 10.0
        out[lbl] = roc_auc_score(ys, o)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    X_full, X_orig, y_orig, cat_cols = build_all(train, test)
    X_tr_all, X_te = X_full.iloc[:n].reset_index(drop=True), X_full.iloc[n:].reset_index(drop=True)
    print(f"features {X_full.shape[1]} ({len(cat_cols)} one-hot cats), orig rows {len(y_orig)} [{time.time() - t0:.0f}s]", flush=True)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    todo = [0] if mode == "pilot" else range(5)
    oof, test_p, iters = np.zeros(n), np.zeros(nt), []
    for k in todo:
        tr, va = folds[k]
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            zc = np.load(ckpt); oof[va] = zc["oof"]; test_p += zc["test_p"] / 5; iters.append(int(zc["it"]))
            print(f"  fold {k} (cached): AUC {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue
        m = fit_fold(X_tr_all.iloc[tr].reset_index(drop=True), y[tr], X_orig, y_orig, cat_cols, seed=k)
        oof[va] = m.predict_proba(Pool(X_tr_all.iloc[va], cat_features=cat_cols))[:, 1]
        tp = m.predict_proba(Pool(X_te, cat_features=cat_cols))[:, 1]
        test_p += tp / 5; it = m.get_best_iteration(); iters.append(it)
        np.savez(ckpt, oof=oof[va], test_p=tp, it=it)
        print(f"  fold {k}: AUC {roc_auc_score(y[va], oof[va]):.5f}, iters {it} [{time.time() - t0:.0f}s]", flush=True)
        del m

    if mode == "pilot":
        va0 = folds[0][1]
        g = pilot_gate(y, train, oof[va0], va0)
        d = g["with"] - g["without"]
        print(f"PILOT stack on fold-0 rows: without {g['without']:.6f}, with {g['with']:.6f}, "
              f"delta {d:+.6f} -> {'CONTINUE' if d >= 2e-5 else 'STOP'}", flush=True)
        log_result(f"{NAME}_pilot_f0", roc_auc_score(y[va0], oof[va0]), 0.0, time.time() - t0,
                   f"CatBoost GPU d6 one-hot + 20k FP + orig w{W_ORIG}, fold 0 only; stack on fold-0 rows "
                   f"{g['without']:.6f} -> {g['with']:.6f} ({d:+.6f})")
    else:
        fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
        auc = roc_auc_score(y, oof)
        np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
        np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), test_p)
        print(f"{NAME}: CV AUC {auc:.5f} folds {np.round(fa, 5)} [{time.time() - t0:.0f}s]", flush=True)
        log_result(NAME, auc, float(np.std(fa)), time.time() - t0,
                   f"CatBoost GPU d6 one-hot + 20k FP + orig w{W_ORIG}, 5f, fold-mean test")
        ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
        pd.DataFrame({"id": ids, TARGET: test_p}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    print(f"done [{time.time() - t0:.0f}s]", flush=True)
