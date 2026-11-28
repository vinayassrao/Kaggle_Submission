"""Shared helpers for Round-2 leak-free soft pseudo-labeling (v40/v41)."""
import gc
import os

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import OOF_DIR
from fe_keys import FLOATS, safe_logit

N_KEYS = 73


def r2_fold_teacher(k, w_lgb=0.55, w_xgb=0.45):
    """Build 100% leak-free fold-k test teacher probabilities from cached tr_k-only v39 & v38 checkpoints."""
    z_lgb = np.load(os.path.join(OOF_DIR, f"v39_pl10_lgb_tree73_f{k}.npz"))
    z_xgb = np.load(os.path.join(OOF_DIR, f"v38_pl10_xgb_gpu_f{k}.npz"))
    lgb_l = z_lgb["test_m"]
    xgb_l = z_xgb["test_m"]
    xgb_s = (xgb_l - xgb_l.mean()) / (xgb_l.std() + 1e-9) * lgb_l.std() + lgb_l.mean()
    p_te = expit(w_lgb * lgb_l + w_xgb * xgb_s)
    t_oof = expit(w_lgb * safe_logit(z_lgb["oof"]) + w_xgb * safe_logit(z_xgb["oof"]))
    return p_te, t_oof


def calibrated_stack_teacher(stack_name="v39_stack", ref_name="v39_pl10_lgb_tree73_full.npy"):
    """Map superior stack ranks onto calibrated refit probabilities for full-data refit only."""
    st = np.load(os.path.join(OOF_DIR, f"{stack_name}_test.npy"))
    ref_sorted = np.sort(np.load(os.path.join(OOF_DIR, ref_name)))
    idx = np.clip((rankdata(st) - 1).astype(int), 0, len(ref_sorted) - 1)
    return ref_sorted[idx]


def mk_df(raw_all, cents, kcnt, knames, rows, E):
    df = raw_all.iloc[rows].reset_index(drop=True)
    extra = pd.DataFrame({
        **{f"cents_{c}": cents[rows, j] for j, c in enumerate(FLOATS)},
        **{f"te_{knames[j]}": E[:, j] for j in range(N_KEYS)},
        **{f"cnt_{knames[j]}": kcnt[rows, j] for j in range(N_KEYS)},
    })
    return pd.concat([df, extra], axis=1)


def encode_aug(kmat, ncat, n_train, test_rows, aug_rows, y_aug, w_aug, eval_rows, smooth, teseed):
    Ka = kmat[aug_rows, :N_KEYS]
    Kb = kmat[eval_rows, :N_KEYS] if eval_rows is not None else None
    Kt = kmat[test_rows, :N_KEYS]
    nt = len(test_rows)
    ya = y_aug[aug_rows]
    Ea_o = np.empty((len(aug_rows), N_KEYS), np.float32)
    Eb_o = np.empty((len(eval_rows), N_KEYS), np.float32) if eval_rows is not None else None
    Et_o = np.empty((nt, N_KEYS), np.float32)
    strat = np.where(aug_rows < n_train, y_aug[aug_rows].astype(int), 0)
    inner = list(StratifiedKFold(5, shuffle=True, random_state=teseed).split(np.zeros(len(aug_rows)), strat))
    wy = ya * w_aug
    pa = float(wy.sum() / w_aug.sum())
    for j in range(N_KEYS):
        nl, col = int(ncat[j]), Ka[:, j]
        for fi, vi in inner:
            p_f = float(wy[fi].sum() / w_aug[fi].sum())
            s = np.bincount(col[fi], weights=wy[fi], minlength=nl)
            c = np.bincount(col[fi], weights=w_aug[fi], minlength=nl)
            Ea_o[vi, j] = ((s + p_f * smooth) / (c + smooth))[col[vi]]
        s = np.bincount(col, weights=wy, minlength=nl)
        c = np.bincount(col, weights=w_aug, minlength=nl)
        rate = (s + pa * smooth) / (c + smooth)
        Et_o[:, j] = rate[Kt[:, j]]
        if Kb is not None:
            Eb_o[:, j] = rate[Kb[:, j]]
    return Ea_o, Eb_o, Et_o


def glm_soft(gbase, n_train, aug_rows, ya_soft, w_aug, Ea, Eb, Et, b_rows):
    sc = StandardScaler().fit(safe_logit(Ea))
    Xa = np.hstack([sc.transform(safe_logit(Ea)), gbase[aug_rows]]).astype(np.float32)
    X_bin = np.vstack([Xa, Xa])
    y_bin = np.concatenate([np.ones(len(aug_rows)), np.zeros(len(aug_rows))])
    sw = np.concatenate([ya_soft * w_aug, (1.0 - ya_soft) * w_aug])
    m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(X_bin, y_bin, sample_weight=sw)
    ga = m.decision_function(Xa)
    gt = m.decision_function(np.hstack([sc.transform(safe_logit(Et)), gbase[n_train:]]).astype(np.float32))
    gb = m.decision_function(np.hstack([sc.transform(safe_logit(Eb)), gbase[b_rows]]).astype(np.float32)) if Eb is not None else None
    del X_bin, Xa
    gc.collect()
    return ga, gb, gt
