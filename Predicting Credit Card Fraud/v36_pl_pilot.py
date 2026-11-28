"""v36_pl_pilot: 100% leak-free Fold-0 test of soft pseudo-labeling on test.csv (299,984 rows).
Step 1: Train baseline v34_tree73 (m=100) strictly on tr (Fold 0) -> predict va and test.
Step 2: Augment tr with (test, p_te) at weights w_pl in (0.5, 1.0) for TE bincount + GLM + LightGBM,
        and evaluate strictly on clean va (y[va] never touched!).
"""
import time
import warnings
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import load, raw_features
from fe_keys import FLOATS, build_key_store, encode_keys, glm_base_matrix, safe_logit

t0 = time.time()
train, test, y = load()
n = len(train); nt = len(test)
raw_tr, raw_te = raw_features(train, test)
raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
gbase = glm_base_matrix(train, test)
test_rows = np.arange(n, n + nt)

LGB_P = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=4, min_child_samples=100,
             feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
             seed=42, verbosity=-1, num_threads=-1)

tr, va = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))[0]

def mk_df(rows, E):
    df = raw_all.iloc[rows].reset_index(drop=True)
    extra = pd.DataFrame({
        **{f"cents_{c}": cents[rows, j] for j, c in enumerate(FLOATS)},
        **{f"te_{knames[j]}": E[:, j] for j in range(73)},
        **{f"cnt_{knames[j]}": kcnt[rows, j] for j in range(73)},
    })
    return pd.concat([df, extra], axis=1)

def glm_fit_pred(a_rows, ya_soft, w_a, Ea, Eb, Et, b_rows):
    sc = StandardScaler().fit(safe_logit(Ea))
    Xa = np.hstack([sc.transform(safe_logit(Ea)), gbase[a_rows]])
    # Binary-equivalent weighted logistic regression: duplicate soft rows with target 1/0 weighted by y*w and (1-y)*w
    X_bin = np.vstack([Xa, Xa])
    y_bin = np.concatenate([np.ones(len(a_rows)), np.zeros(len(a_rows))])
    sw = np.concatenate([ya_soft * w_a, (1.0 - ya_soft) * w_a])
    m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(X_bin, y_bin, sample_weight=sw)
    ga = m.decision_function(Xa)
    gt = m.decision_function(np.hstack([sc.transform(safe_logit(Et)), gbase[n:]])) if Et is not None else None
    gb = m.decision_function(np.hstack([sc.transform(safe_logit(Eb)), gbase[b_rows]])) if Eb is not None else None
    return ga, gb, gt

# Step 1: Clean Fold-0 teacher (tr only)
Ea, Eb, Et = encode_keys(kmat, ncat, y, n, tr, va, smooth=100.0, teseed=2)
sc = StandardScaler().fit(safe_logit(Ea))
Xa_g = np.hstack([sc.transform(safe_logit(Ea)), gbase[tr]])
m0 = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa_g, y[tr])
ga0 = m0.decision_function(Xa_g)
gb0 = m0.decision_function(np.hstack([sc.transform(safe_logit(Eb)), gbase[va]]))
gt0 = m0.decision_function(np.hstack([sc.transform(safe_logit(Et)), gbase[n:]]))

Xa0, Xb0, Xt0 = mk_df(tr, Ea), mk_df(va, Eb), mk_df(test_rows, Et)
dtr0 = lgb.Dataset(Xa0, y[tr], init_score=ga0)
dva0 = lgb.Dataset(Xb0, y[va], init_score=gb0, reference=dtr0)
bst0 = lgb.train(LGB_P, dtr0, 30000, valid_sets=[dva0], callbacks=[lgb.early_stopping(300, verbose=False)])
it0 = bst0.best_iteration
vm0 = bst0.predict(Xb0, raw_score=True, num_iteration=it0) + gb0
p_te = expit(bst0.predict(Xt0, raw_score=True, num_iteration=it0) + gt0)
base_auc = roc_auc_score(y[va], vm0)
print(f"Teacher Fold 0 (tr only): AUC {base_auc:.5f} ({it0} trees, {time.time()-t0:.0f}s)", flush=True)

# Step 2: Leak-free pseudo-label student on (tr + test)
# Combine tr and test indices into a unified array y_aug of length n + nt
y_aug = np.zeros(n + nt, dtype=np.float64)
y_aug[:n] = y
y_aug[n:] = p_te

def encode_aug(aug_rows, w_aug, smooth=100.0, teseed=2):
    """Weighted OOF bincount TE on aug_rows (tr + test), evaluated on va."""
    Ka, Kb = kmat[aug_rows, :73], kmat[va, :73]
    ya = y_aug[aug_rows]
    Ea_o = np.empty((len(aug_rows), 73), np.float32)
    Eb_o = np.empty((len(va), 73), np.float32)
    # Stratify on binary indicator (real train rows keep y, test rows bin as 0 for fold split)
    strat = np.where(aug_rows < n, y_aug[aug_rows].astype(int), 0)
    inner = list(StratifiedKFold(5, shuffle=True, random_state=teseed).split(np.zeros(len(aug_rows)), strat))
    wy = ya * w_aug
    pa = float(wy.sum() / w_aug.sum())
    for j in range(73):
        nl, col = int(ncat[j]), Ka[:, j]
        for fi, vi in inner:
            p_f = float(wy[fi].sum() / w_aug[fi].sum())
            s = np.bincount(col[fi], weights=wy[fi], minlength=nl)
            c = np.bincount(col[fi], weights=w_aug[fi], minlength=nl)
            Ea_o[vi, j] = ((s + p_f * smooth) / (c + smooth))[col[vi]]
        s = np.bincount(col, weights=wy, minlength=nl)
        c = np.bincount(col, weights=w_aug, minlength=nl)
        Eb_o[:, j] = ((s + pa * smooth) / (c + smooth))[Kb[:, j]]
    return Ea_o, Eb_o

aug_rows = np.concatenate([tr, test_rows])
for w_pl in (0.5, 1.0):
    t1 = time.time()
    w_aug = np.concatenate([np.ones(len(tr)), np.full(nt, w_pl)])
    Ea_p, Eb_p = encode_aug(aug_rows, w_aug, smooth=100.0, teseed=2)
    ga_p, gb_p, _ = glm_fit_pred(aug_rows, y_aug[aug_rows], w_aug, Ea_p, Eb_p, None, va)
    Xa_p, Xb_p = mk_df(aug_rows, Ea_p), mk_df(va, Eb_p)
    # LightGBM binary with soft targets via duplicate rows (weight w * y, w * (1-y))
    Xa_bin = pd.concat([Xa_p, Xa_p], ignore_index=True)
    y_bin = np.concatenate([np.ones(len(aug_rows)), np.zeros(len(aug_rows))])
    sw_bin = np.concatenate([y_aug[aug_rows] * w_aug, (1.0 - y_aug[aug_rows]) * w_aug])
    ga_bin = np.concatenate([ga_p, ga_p])
    dtr_p = lgb.Dataset(Xa_bin, y_bin, weight=sw_bin, init_score=ga_bin)
    dva_p = lgb.Dataset(Xb_p, y[va], init_score=gb_p, reference=dtr_p)
    bst_p = lgb.train(LGB_P, dtr_p, 30000, valid_sets=[dva_p], callbacks=[lgb.early_stopping(300, verbose=False)])
    it_p = bst_p.best_iteration
    vm_p = bst_p.predict(Xb_p, raw_score=True, num_iteration=it_p) + gb_p
    auc_p = roc_auc_score(y[va], vm_p)
    print(f"Student w_pl={w_pl}: GLM {roc_auc_score(y[va], gb_p):.5f} -> Boost {auc_p:.5f} (delta {auc_p - base_auc:+.5f}, {it_p} trees, {time.time()-t1:.0f}s)", flush=True)
