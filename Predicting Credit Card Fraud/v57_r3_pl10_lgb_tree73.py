"""v57 - 10-fold Round-3 cross-teacher soft PL LightGBM (num_leaves=4 + 20k orig_logit/orig_te/bal_cnt/profiles + tree73),
distilling leak-free 0.95180 5-model fold teacher in CV and 0.952754 v55_wide_fp_stack on full refit.
"""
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
from pl_utils import encode_aug, glm_soft, mk_df
from v50_realmlp_fp import build_generator_features
from v56_r3_pl10_xgb_gpu import r3_fold_teacher, v55_calibrated_teacher

NAME = "v57_r3_pl10_lgb_tree73"
NF = 10
W_PL = 0.55
SEEDS = [(1, 137, 50.0), (2, 2026, 100.0), (3, 777, 150.0)]

LGB_P = dict(
    objective="binary", metric="auc", learning_rate=0.02, num_leaves=4, min_child_samples=150,
    feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, max_bin=255,
    verbosity=-1, num_threads=-1,
)

if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    fp_all = build_generator_features(train, test)
    fp_keep = [c for c in fp_all.columns if not c.startswith("d1_")]
    fp_num = fp_all[fp_keep].astype(np.float32)
    del fp_all

    raw_tr, raw_te = raw_features(train, test)
    raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
    del raw_tr, raw_te
    knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
    gbase = glm_base_matrix(train, test)
    test_rows = np.arange(n, n + nt)
    gc.collect()

    def build_lgb_df(rows, E):
        df = mk_df(raw_all, cents, kcnt, knames, rows, E)
        return pd.concat([df, fp_num.iloc[rows].reset_index(drop=True)], axis=1)

    folds = list(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof_teacher, oof, glm_oof, test_m = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(nt)
    iters = []

    for k, (tr, va) in enumerate(folds):
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            oof_teacher[va] = z["teacher"]; oof[va] = z["oof"]; glm_oof[va] = z["glm"]
            test_m += z["test_m"] / NF; iters.extend(z["iters"].tolist())
            print(f"  fold {k + 1} (cached): teacher {roc_auc_score(y[va], oof_teacher[va]):.5f} -> student {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue

        p_te_k, t_oof_k = r3_fold_teacher(k)
        oof_teacher[va] = t_oof_k
        y_aug = np.concatenate([y.astype(np.float64), p_te_k])
        aug_rows = np.concatenate([tr, test_rows])
        w_aug = np.concatenate([np.ones(len(tr)), np.full(nt, W_PL)])
        vm_s_sum = np.zeros(len(va)); gb_s_sum = np.zeros(len(va)); tm_fold = np.zeros(nt); f_iters = []

        for teseed, mseed, smooth in SEEDS:
            Ea_p, Eb_p, Et_p = encode_aug(kmat, ncat, n, test_rows, aug_rows, y_aug, w_aug, va, smooth=smooth, teseed=teseed)
            ga_p, gb_p, gt_p = glm_soft(gbase, n, aug_rows, y_aug[aug_rows], w_aug, Ea_p, Eb_p, Et_p, va)
            X_aug = build_lgb_df(aug_rows, Ea_p)
            X_bin = pd.concat([X_aug, X_aug], ignore_index=True)
            y_bin = np.concatenate([np.ones(len(aug_rows)), np.zeros(len(aug_rows))])
            sw_bin = np.concatenate([y_aug[aug_rows] * w_aug, (1.0 - y_aug[aug_rows]) * w_aug])
            ga_bin = np.concatenate([ga_p, ga_p])
            X_va = build_lgb_df(va, Eb_p)
            X_te = build_lgb_df(test_rows, Et_p)
            dtr_p = lgb.Dataset(X_bin, label=y_bin, weight=sw_bin, init_score=ga_bin)
            dva_p = lgb.Dataset(X_va, label=y[va], init_score=gb_p, reference=dtr_p)
            bst_p = lgb.train(
                {**LGB_P, "seed": mseed}, dtr_p, num_boost_round=30000, valid_sets=[dva_p],
                callbacks=[lgb.early_stopping(300, verbose=False)],
            )
            it_p = bst_p.best_iteration; f_iters.append(it_p)
            vm_s_sum += (gb_p + bst_p.predict(X_va, num_iteration=it_p, raw_score=True)) / len(SEEDS)
            gb_s_sum += gb_p / len(SEEDS)
            tm_fold += (gt_p + bst_p.predict(X_te, num_iteration=it_p, raw_score=True)) / len(SEEDS)
            del dtr_p, dva_p, X_aug, X_bin, X_va, X_te, bst_p
            gc.collect()

        oof[va] = expit(vm_s_sum); glm_oof[va] = expit(gb_s_sum); test_m += tm_fold / NF; iters.extend(f_iters)
        np.savez(ckpt, teacher=oof_teacher[va], oof=oof[va], glm=glm_oof[va], test_m=tm_fold, iters=np.array(f_iters))
        print(f"  fold {k + 1}: teacher {roc_auc_score(y[va], oof_teacher[va]):.5f} -> student {roc_auc_score(y[va], oof[va]):.5f} [{time.time() - t0:.0f}s]", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc, t_auc, g_auc = roc_auc_score(y, oof), roc_auc_score(y, oof_teacher), roc_auc_score(y, glm_oof)
    print(f"{NAME}: CV AUC {auc:.5f} (teacher {t_auc:.5f}, delta {auc - t_auc:+.5f}) | GLM {g_auc:.5f} | mean trees {np.mean(iters):.0f} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_glm_oof.npy"), glm_oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), expit(test_m))

    p_te_calib = v55_calibrated_teacher()
    y_aug_full = np.concatenate([y.astype(np.float64), p_te_calib])
    aug_all = np.arange(n + nt)
    w_all = np.concatenate([np.ones(n), np.full(nt, W_PL)])
    n_rounds = int(round(np.mean(iters) * 1.11))
    full_m = np.zeros(nt)
    y_bin_full = np.concatenate([np.ones(len(aug_all)), np.zeros(len(aug_all))])
    sw_bin_full = np.concatenate([y_aug_full * w_all, (1.0 - y_aug_full) * w_all])
    for teseed, mseed, smooth in SEEDS:
        Ea_p, _, Et_p = encode_aug(kmat, ncat, n, test_rows, aug_all, y_aug_full, w_all, None, smooth=smooth, teseed=teseed)
        ga_p, _, gt_p = glm_soft(gbase, n, aug_all, y_aug_full, w_all, Ea_p, None, Et_p, None)
        X_all = build_lgb_df(aug_all, Ea_p)
        X_all_bin = pd.concat([X_all, X_all], ignore_index=True)
        ga_all_bin = np.concatenate([ga_p, ga_p])
        X_te = build_lgb_df(test_rows, Et_p)
        dtr_p = lgb.Dataset(X_all_bin, label=y_bin_full, weight=sw_bin_full, init_score=ga_all_bin)
        bst_p = lgb.train({**LGB_P, "seed": mseed}, dtr_p, num_boost_round=n_rounds)
        full_m += (gt_p + bst_p.predict(X_te, num_iteration=n_rounds, raw_score=True)) / len(SEEDS)
        del dtr_p, X_all, X_all_bin, X_te, bst_p
        gc.collect()

    final_test = expit(full_m)
    np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), final_test)
    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: final_test}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(NAME, auc, np.std(fa), time.time() - t0,
               f"R3 PL w={W_PL} GLM-boost LGB 10f lg4 + 20k FP/profiles + tree73 (CV teacher {t_auc:.5f}, refit v55 0.95275), full refit")
    print("done", flush=True)
