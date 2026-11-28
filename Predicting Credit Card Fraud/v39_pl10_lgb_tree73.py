"""v39 - 10-fold leak-free soft pseudo-labeling on test.csv (299,984 rows) with LightGBM + N_TREE_KEYS=73.
10-fold upgrade of v36_pl_lgb5_tree73 (0.95145 -> +0.00005 stack gain) with per-fold .npz checkpoints.
For each fold k of StratifiedKFold(10, seed=42):
  - Teacher (2-seed v34_tree73 LGB: 0:42:20 and 2:2026:100) trains STRICTLY on tr_k -> p_te_k.
  - Student (2-seed, w_pl=0.5) trains on tr_k + (test, p_te_k) for TE bincount, GLM, and LightGBM, evaluated on clean va_k.
Full refit uses calibrated ensemble probability teacher (0.5*v34_full + 0.25*v17b_full + 0.25*v28_full).
"""
import os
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

from common import DATA, OOF_DIR, SUB_DIR, TARGET, load, log_result, raw_features
from fe_keys import FLOATS, build_key_store, encode_keys, glm_base_matrix, safe_logit

NAME = "v39_pl10_lgb_tree73"
NF = 10
W_PL = 0.5
SEEDS = [(0, 42, 20.0), (2, 2026, 100.0)]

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
             verbosity=-1, num_threads=-1)


def mk_df(rows, E):
    df = raw_all.iloc[rows].reset_index(drop=True)
    extra = pd.DataFrame({
        **{f"cents_{c}": cents[rows, j] for j, c in enumerate(FLOATS)},
        **{f"te_{knames[j]}": E[:, j] for j in range(73)},
        **{f"cnt_{knames[j]}": kcnt[rows, j] for j in range(73)},
    })
    return pd.concat([df, extra], axis=1)


def encode_aug(aug_rows, y_aug, w_aug, eval_rows, smooth, teseed):
    Ka = kmat[aug_rows, :73]
    Kb = kmat[eval_rows, :73] if eval_rows is not None else None
    Kt = kmat[test_rows, :73]
    ya = y_aug[aug_rows]
    Ea_o = np.empty((len(aug_rows), 73), np.float32)
    Eb_o = np.empty((len(eval_rows), 73), np.float32) if eval_rows is not None else None
    Et_o = np.empty((nt, 73), np.float32)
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
        rate = (s + pa * smooth) / (c + smooth)
        Et_o[:, j] = rate[Kt[:, j]]
        if Kb is not None:
            Eb_o[:, j] = rate[Kb[:, j]]
    return Ea_o, Eb_o, Et_o


def glm_soft(aug_rows, ya_soft, w_aug, Ea, Eb, Et, b_rows):
    sc = StandardScaler().fit(safe_logit(Ea))
    Xa = np.hstack([sc.transform(safe_logit(Ea)), gbase[aug_rows]])
    X_bin = np.vstack([Xa, Xa])
    y_bin = np.concatenate([np.ones(len(aug_rows)), np.zeros(len(aug_rows))])
    sw = np.concatenate([ya_soft * w_aug, (1.0 - ya_soft) * w_aug])
    m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(X_bin, y_bin, sample_weight=sw)
    ga = m.decision_function(Xa)
    gt = m.decision_function(np.hstack([sc.transform(safe_logit(Et)), gbase[n:]]))
    gb = m.decision_function(np.hstack([sc.transform(safe_logit(Eb)), gbase[b_rows]])) if Eb is not None else None
    return ga, gb, gt


if __name__ == "__main__":
    folds = list(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof_teacher = np.zeros(n); oof = np.zeros(n); glm_oof = np.zeros(n); test_m = np.zeros(nt)
    iters = []

    for k, (tr, va) in enumerate(folds):
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            oof_teacher[va] = z["teacher"]; oof[va] = z["oof"]; glm_oof[va] = z["glm"]
            test_m += z["test_m"] / NF; iters.extend(z["iters"].tolist())
            print(f"  fold {k + 1} (cached): teacher {roc_auc_score(y[va], oof_teacher[va]):.5f} -> student {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue

        # 1. Clean tr-only 2-seed LGB teacher -> p_te_k
        tm_sum = np.zeros(nt); vm_t_sum = np.zeros(len(va))
        for teseed, mseed, smooth in SEEDS:
            Ea, Eb, Et = encode_keys(kmat, ncat, y, n, tr, va, smooth=smooth, teseed=teseed)
            sc = StandardScaler().fit(safe_logit(Ea))
            Xa_g = np.hstack([sc.transform(safe_logit(Ea)), gbase[tr]])
            m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa_g, y[tr])
            ga = m.decision_function(Xa_g)
            gb = m.decision_function(np.hstack([sc.transform(safe_logit(Eb)), gbase[va]]))
            gt = m.decision_function(np.hstack([sc.transform(safe_logit(Et)), gbase[n:]]))
            Xa, Xb, Xt = mk_df(tr, Ea), mk_df(va, Eb), mk_df(test_rows, Et)
            dtr = lgb.Dataset(Xa, y[tr], init_score=ga)
            dva = lgb.Dataset(Xb, y[va], init_score=gb, reference=dtr)
            bst = lgb.train({**LGB_P, "seed": mseed}, dtr, 30000, valid_sets=[dva], callbacks=[lgb.early_stopping(300, verbose=False)])
            it = bst.best_iteration
            vm_t_sum += (bst.predict(Xb, raw_score=True, num_iteration=it) + gb) / len(SEEDS)
            tm_sum += (bst.predict(Xt, raw_score=True, num_iteration=it) + gt) / len(SEEDS)
        oof_teacher[va] = expit(vm_t_sum)
        p_te_k = expit(tm_sum)

        # 2. Student on tr + (test, p_te_k)
        y_aug = np.concatenate([y.astype(np.float64), p_te_k])
        aug_rows = np.concatenate([tr, test_rows])
        w_aug = np.concatenate([np.ones(len(tr)), np.full(nt, W_PL)])
        vm_s_sum = np.zeros(len(va)); gb_s_sum = np.zeros(len(va)); tm_fold = np.zeros(nt); f_iters = []
        for teseed, mseed, smooth in SEEDS:
            Ea_p, Eb_p, Et_p = encode_aug(aug_rows, y_aug, w_aug, va, smooth=smooth, teseed=teseed)
            ga_p, gb_p, gt_p = glm_soft(aug_rows, y_aug[aug_rows], w_aug, Ea_p, Eb_p, Et_p, va)
            Xa_p, Xb_p, Xt_p = mk_df(aug_rows, Ea_p), mk_df(va, Eb_p), mk_df(test_rows, Et_p)
            Xa_bin = pd.concat([Xa_p, Xa_p], ignore_index=True)
            y_bin = np.concatenate([np.ones(len(aug_rows)), np.zeros(len(aug_rows))])
            sw_bin = np.concatenate([y_aug[aug_rows] * w_aug, (1.0 - y_aug[aug_rows]) * w_aug])
            ga_bin = np.concatenate([ga_p, ga_p])
            dtr_p = lgb.Dataset(Xa_bin, y_bin, weight=sw_bin, init_score=ga_bin)
            dva_p = lgb.Dataset(Xb_p, y[va], init_score=gb_p, reference=dtr_p)
            bst_p = lgb.train({**LGB_P, "seed": mseed}, dtr_p, 30000, valid_sets=[dva_p], callbacks=[lgb.early_stopping(300, verbose=False)])
            it_p = bst_p.best_iteration; f_iters.append(it_p)
            vm = bst_p.predict(Xb_p, raw_score=True, num_iteration=it_p) + gb_p
            tm = bst_p.predict(Xt_p, raw_score=True, num_iteration=it_p) + gt_p
            vm_s_sum += vm / len(SEEDS); gb_s_sum += gb_p / len(SEEDS); tm_fold += tm / len(SEEDS)
        oof[va] = expit(vm_s_sum); glm_oof[va] = expit(gb_s_sum); test_m += tm_fold / NF; iters.extend(f_iters)
        np.savez(ckpt, teacher=oof_teacher[va], oof=oof[va], glm=glm_oof[va], test_m=tm_fold, iters=np.array(f_iters))
        print(f"  fold {k + 1}: teacher {roc_auc_score(y[va], oof_teacher[va]):.5f} -> student {roc_auc_score(y[va], oof[va]):.5f} (GLM {roc_auc_score(y[va], glm_oof[va]):.5f}) [{time.time() - t0:.0f}s]", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc, t_auc, g_auc = roc_auc_score(y, oof), roc_auc_score(y, oof_teacher), roc_auc_score(y, glm_oof)
    print(f"{NAME}: CV AUC {auc:.5f} (teacher {t_auc:.5f}, delta {auc - t_auc:+.5f}) | GLM {g_auc:.5f} | mean trees {np.mean(iters):.0f} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_glm_oof.npy"), glm_oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), expit(test_m))

    # Full refit using calibrated ensemble probability teacher on test
    p_te_calib = (0.5 * np.load(os.path.join(OOF_DIR, "v34_glm_lgb10_tree73_full.npy"))
                  + 0.25 * np.load(os.path.join(OOF_DIR, "v17b_glm_lgb10_s100_full.npy"))
                  + 0.25 * np.load(os.path.join(OOF_DIR, "v28_glm_xgb10_gpu_full.npy")))
    y_aug_full = np.concatenate([y.astype(np.float64), p_te_calib])
    aug_all = np.arange(n + nt)
    w_all = np.concatenate([np.ones(n), np.full(nt, W_PL)])
    n_rounds = int(round(np.mean(iters) * 1.11))
    full_m = np.zeros(nt)
    for teseed, mseed, smooth in SEEDS:
        Ea_p, _, Et_p = encode_aug(aug_all, y_aug_full, w_all, None, smooth=smooth, teseed=teseed)
        ga_p, _, gt_p = glm_soft(aug_all, y_aug_full, w_all, Ea_p, None, Et_p, None)
        Xa_p, Xt_p = mk_df(aug_all, Ea_p), mk_df(test_rows, Et_p)
        Xa_bin = pd.concat([Xa_p, Xa_p], ignore_index=True)
        y_bin = np.concatenate([np.ones(n + nt), np.zeros(n + nt)])
        sw_bin = np.concatenate([y_aug_full * w_all, (1.0 - y_aug_full) * w_all])
        ga_bin = np.concatenate([ga_p, ga_p])
        bst_p = lgb.train({**LGB_P, "seed": mseed}, lgb.Dataset(Xa_bin, y_bin, weight=sw_bin, init_score=ga_bin), n_rounds)
        full_m += (bst_p.predict(Xt_p, raw_score=True, num_iteration=n_rounds) + gt_p) / len(SEEDS)
    final_test = expit(full_m)
    np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), final_test)
    print(f"  full refit done ({n_rounds} trees x {len(SEEDS)} seeds)", flush=True)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: final_test}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(NAME, auc, np.std(fa), time.time() - t0,
               f"Pseudo-label w={W_PL} GLM-boost lgb 10-fold, tree73, seeds 0:42:20,2:2026:100 (teacher {t_auc:.5f}, GLM {g_auc:.5f}), full refit")
