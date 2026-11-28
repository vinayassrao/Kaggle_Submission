"""v41 - 10-fold Round-2 cross-teacher soft pseudo-labeling with 4-leaf LightGBM (m={50,100,150})."""
import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import DATA, OOF_DIR, SUB_DIR, TARGET, load, log_result, raw_features
from fe_keys import build_key_store, glm_base_matrix
from pl_utils import calibrated_stack_teacher, encode_aug, glm_soft, mk_df, r2_fold_teacher

NAME = "v41_r2_pl10_lgb_tree73"
NF = 10
W_PL = 0.5
SEEDS = [(1, 137, 50.0), (2, 2026, 100.0), (3, 777, 150.0)]

LGB_P = dict(
    objective="binary", metric="auc", learning_rate=0.02, num_leaves=4, min_child_samples=100,
    feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
    verbosity=-1, num_threads=-1,
)

if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    raw_tr, raw_te = raw_features(train, test)
    raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
    knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
    gbase = glm_base_matrix(train, test)
    test_rows = np.arange(n, n + nt)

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

        p_te_k, t_oof_k = r2_fold_teacher(k)
        oof_teacher[va] = t_oof_k
        y_aug = np.concatenate([y.astype(np.float64), p_te_k])
        aug_rows = np.concatenate([tr, test_rows])
        w_aug = np.concatenate([np.ones(len(tr)), np.full(nt, W_PL)])
        vm_s_sum = np.zeros(len(va)); gb_s_sum = np.zeros(len(va)); tm_fold = np.zeros(nt); f_iters = []

        for teseed, mseed, smooth in SEEDS:
            Ea_p, Eb_p, Et_p = encode_aug(kmat, ncat, n, test_rows, aug_rows, y_aug, w_aug, va, smooth=smooth, teseed=teseed)
            ga_p, gb_p, gt_p = glm_soft(gbase, n, aug_rows, y_aug[aug_rows], w_aug, Ea_p, Eb_p, Et_p, va)
            Xa_p = mk_df(raw_all, cents, kcnt, knames, aug_rows, Ea_p)
            Xb_p = mk_df(raw_all, cents, kcnt, knames, va, Eb_p)
            Xt_p = mk_df(raw_all, cents, kcnt, knames, test_rows, Et_p)
            Xa_bin = pd.concat([Xa_p, Xa_p], ignore_index=True)
            y_bin = np.concatenate([np.ones(len(aug_rows)), np.zeros(len(aug_rows))])
            sw_bin = np.concatenate([y_aug[aug_rows] * w_aug, (1.0 - y_aug[aug_rows]) * w_aug])
            ga_bin = np.concatenate([ga_p, ga_p])
            dtr_p = lgb.Dataset(Xa_bin, y_bin, weight=sw_bin, init_score=ga_bin)
            dva_p = lgb.Dataset(Xb_p, y[va], init_score=gb_p, reference=dtr_p)
            bst_p = lgb.train({**LGB_P, "seed": mseed}, dtr_p, 30000, valid_sets=[dva_p], callbacks=[lgb.early_stopping(300, verbose=False)])
            it_p = bst_p.best_iteration; f_iters.append(it_p)
            vm_s_sum += (bst_p.predict(Xb_p, raw_score=True, num_iteration=it_p) + gb_p) / len(SEEDS)
            gb_s_sum += gb_p / len(SEEDS)
            tm_fold += (bst_p.predict(Xt_p, raw_score=True, num_iteration=it_p) + gt_p) / len(SEEDS)
            del Xa_p, Xa_bin, dtr_p, dva_p, bst_p
            gc.collect()

        oof[va] = expit(vm_s_sum); glm_oof[va] = expit(gb_s_sum); test_m += tm_fold / NF; iters.extend(f_iters)
        np.savez(ckpt, teacher=oof_teacher[va], oof=oof[va], glm=glm_oof[va], test_m=tm_fold, iters=np.array(f_iters))
        print(f"  fold {k + 1}: teacher {roc_auc_score(y[va], oof_teacher[va]):.5f} -> student {roc_auc_score(y[va], oof[va]):.5f} (GLM {roc_auc_score(y[va], glm_oof[va]):.5f}) [{time.time() - t0:.0f}s]", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc, t_auc, g_auc = roc_auc_score(y, oof), roc_auc_score(y, oof_teacher), roc_auc_score(y, glm_oof)
    print(f"{NAME}: CV AUC {auc:.5f} (teacher {t_auc:.5f}, delta {auc - t_auc:+.5f}) | GLM {g_auc:.5f} | mean trees {np.mean(iters):.0f} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_glm_oof.npy"), glm_oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), expit(test_m))

    p_te_calib = calibrated_stack_teacher()
    y_aug_full = np.concatenate([y.astype(np.float64), p_te_calib])
    aug_all = np.arange(n + nt)
    w_all = np.concatenate([np.ones(n), np.full(nt, W_PL)])
    n_rounds = int(round(np.mean(iters) * 1.11))
    full_m = np.zeros(nt)
    for teseed, mseed, smooth in SEEDS:
        Ea_p, _, Et_p = encode_aug(kmat, ncat, n, test_rows, aug_all, y_aug_full, w_all, None, smooth=smooth, teseed=teseed)
        ga_p, _, gt_p = glm_soft(gbase, n, aug_all, y_aug_full, w_all, Ea_p, None, Et_p, None)
        Xa_p, Xt_p = mk_df(raw_all, cents, kcnt, knames, aug_all, Ea_p), mk_df(raw_all, cents, kcnt, knames, test_rows, Et_p)
        Xa_bin = pd.concat([Xa_p, Xa_p], ignore_index=True)
        y_bin = np.concatenate([np.ones(n + nt), np.zeros(n + nt)])
        sw_bin = np.concatenate([y_aug_full * w_all, (1.0 - y_aug_full) * w_all])
        ga_bin = np.concatenate([ga_p, ga_p])
        bst_p = lgb.train({**LGB_P, "seed": mseed}, lgb.Dataset(Xa_bin, y_bin, weight=sw_bin, init_score=ga_bin), n_rounds)
        full_m += (bst_p.predict(Xt_p, raw_score=True, num_iteration=n_rounds) + gt_p) / len(SEEDS)
        del Xa_p, Xa_bin, bst_p
        gc.collect()
    final_test = expit(full_m)
    np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), final_test)
    print(f"  full refit done ({n_rounds} trees x {len(SEEDS)} seeds)", flush=True)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: final_test}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(NAME, auc, np.std(fa), time.time() - t0,
               f"R2 PL w={W_PL} GLM-boost lgb 10-fold, tree73, seeds 1:137:50,2:2026:100,3:777:150 (teacher {t_auc:.5f}, GLM {g_auc:.5f}), full refit")
    print("done", flush=True)
