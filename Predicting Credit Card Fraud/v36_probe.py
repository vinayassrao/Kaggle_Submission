"""v36_probe:
1) Check v35_tabm weights in nnlr_l0.0001 and lr_C0.05 across all 14 members (why it scored +0.00018 on Fold 0 blend yet +0.00000 in 14-way lr_C0.05).
2) Test clean 73-key GLM + higher tree capacity (num_leaves=8, 16, 31, max_bin=1023) AND standalone LightGBM (no init_score, 73 TE keys) on Fold 0.
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import OOF_DIR, load, raw_features
from fe_keys import FLOATS, build_key_store, encode_keys, glm_base_matrix, rank_logit, safe_logit

train, test, y = load()
n = len(y)
POOL = ["v17_glm_lgb10", "v17b_glm_lgb10_s100", "v28_glm_xgb10_gpu", "v19_sparse_glm_10f", "v16_glm_lgb",
        "v26_realmlp", "v27_digit_cnn", "v11_ebm", "v22_lgb4_raw", "v10_spline_logreg", "v28_glm_only",
        "v25_gpt2", "v34_glm_lgb10_tree73", "v35_tabm"]
NATIVE10 = ("lgb10", "xgb10", "_10f", "glm_only", "tree73")

def load_oof(m):
    o = np.load(os.path.join(OOF_DIR, f"{m}_oof.npy"))
    k = 10 if any(t in m for t in NATIVE10) else 5
    z = safe_logit(o); zs = np.zeros_like(z)
    for _, va in StratifiedKFold(k, shuffle=True, random_state=42).split(np.zeros(n), y):
        zs[va] = (z[va] - z[va].mean()) / (z[va].std() + 1e-12)
    return rank_logit(zs)

Z = np.column_stack([load_oof(m) for m in POOL])
lr = LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=200).fit(Z, y)
print("14-member LogReg C=0.05 coefs:")
for m, c in zip(POOL, lr.coef_[0]):
    print(f"  {m:24s}: {c:+.4f}")

def nn_logreg(Zm, yy, lam=1e-4):
    M = Zm.shape[1]
    def f(w):
        s = Zm @ w[:M] + w[M]
        loss = np.mean(np.logaddexp(0, s) - yy * s) + lam * np.sum(w[:M] ** 2)
        p = expit(s); g = np.r_[Zm.T @ (p - yy) / len(yy) + 2 * lam * w[:M], np.mean(p - yy)]
        return loss, g
    return minimize(f, np.r_[np.full(M, 1.0 / M), -4.0], jac=True, method="L-BFGS-B", bounds=[(0, None)] * M + [(None, None)]).x

w = nn_logreg(Z, y, 1e-4)
print("\n14-member nnlr weights:")
for m, c in zip(POOL, w[:-1]):
    print(f"  {m:24s}: {c:.4f}")

# Check nnlr nested CV with vs without v35_tabm
r01 = lambda v: (rankdata(v) - 1) / (len(v) - 1)
for label, cols in [("v34 (13)", list(range(13))), ("v34+tabm (14)", list(range(14)))]:
    scores = []
    for s in (43, 44, 45):
        p = np.zeros(n)
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(n), y):
            ww = nn_logreg(Z[tr][:, cols], y[tr], 1e-4)
            p[va] = r01(Z[va][:, cols] @ ww[:-1] + ww[-1])
        scores.append(roc_auc_score(y, p))
    print(f"nnlr {label:15s}: {np.mean(scores):.5f} {np.round(scores, 5)}")

# ---- Part 2: Fold 0 clean 73-key tree capacity probe ----
raw_tr, raw_te = raw_features(train, test)
raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
gbase = glm_base_matrix(train, test)
tr, va = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))[0]
Ea, Eb, _ = encode_keys(kmat, ncat, y, n, tr, va, smooth=100.0, teseed=2)
sc = StandardScaler().fit(safe_logit(Ea))
Xa_g = np.hstack([sc.transform(safe_logit(Ea)), gbase[tr]])
Xb_g = np.hstack([sc.transform(safe_logit(Eb)), gbase[va]])
m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa_g, y[tr])
ga, gb = m.decision_function(Xa_g), m.decision_function(Xb_g)

def mk_df(rows, E):
    df = raw_all.iloc[rows].reset_index(drop=True)
    extra = pd.DataFrame({
        **{f"cents_{c}": cents[rows, j] for j, c in enumerate(FLOATS)},
        **{f"te_{knames[j]}": E[:, j] for j in range(73)},
        **{f"cnt_{knames[j]}": kcnt[rows, j] for j in range(73)},
    })
    return pd.concat([df, extra], axis=1)

Xa, Xb = mk_df(tr, Ea), mk_df(va, Eb)
for tag, use_init, lp in [
    ("lgb_init_l4_b255", True, dict(num_leaves=4, min_child_samples=100, lambda_l2=1.0, max_bin=255)),
    ("lgb_init_l8_b1023", True, dict(num_leaves=8, min_child_samples=150, lambda_l2=5.0, max_bin=1023)),
    ("lgb_init_l16_b1023", True, dict(num_leaves=16, min_child_samples=300, lambda_l2=10.0, max_bin=1023)),
    ("lgb_noinit_l15_b1023", False, dict(num_leaves=15, min_child_samples=200, lambda_l2=10.0, max_bin=1023)),
    ("lgb_noinit_l31_b1023", False, dict(num_leaves=31, min_child_samples=300, lambda_l2=20.0, max_bin=1023)),
]:
    t1 = time.time()
    p = dict(objective="binary", metric="auc", learning_rate=0.02, feature_fraction=0.5, bagging_fraction=0.8,
             bagging_freq=1, seed=42, verbosity=-1, num_threads=-1, **lp)
    dtr = lgb.Dataset(Xa, y[tr], init_score=ga if use_init else None)
    dva = lgb.Dataset(Xb, y[va], init_score=gb if use_init else None, reference=dtr)
    bst = lgb.train(p, dtr, 30000, valid_sets=[dva], callbacks=[lgb.early_stopping(300, verbose=False)])
    it = bst.best_iteration
    vm = bst.predict(Xb, raw_score=True, num_iteration=it) + (gb if use_init else 0.0)
    print(f"  {tag:22s}: Fold0 AUC {roc_auc_score(y[va], vm):.5f} ({it} trees, {time.time()-t1:.0f}s)", flush=True)
