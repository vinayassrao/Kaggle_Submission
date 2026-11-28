"""v48 - 10-fold multi-seed NO-TE GPU XGBoost (lossguide lg=4/4/5) + Round-2 leak-free soft pseudo-labels."""
import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import DATA, OOF_DIR, SUB_DIR, TARGET, load, log_result, raw_features
from fe_keys import build_key_store
from pl_utils import calibrated_stack_teacher, r2_fold_teacher
from v45_xgb_raw_pl10_gpu import build_note_frame

NAME = "v48_xgb_lg4_note_pl10_gpu"
NF = 10
W_PL = 0.50
# (model_seed, max_leaves, colsample_bytree)
SEEDS = [(42, 4, 0.50), (137, 4, 0.45), (2026, 5, 0.55)]

BASE_XGB = dict(
    objective="binary:logistic",
    eval_metric="auc",
    grow_policy="lossguide",
    max_depth=0,
    learning_rate=0.03,
    min_child_weight=15,
    subsample=0.8,
    reg_lambda=2.0,
    tree_method="hist",
    device="cuda",
    max_cat_to_onehot=16,
    nthread=8,
)

if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    raw_tr, raw_te = raw_features(train, test)
    raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
    knames, kmat, kcnt, _, cents = build_key_store(train, test)
    X_all = build_note_frame(train, test, raw_all, knames, kmat, kcnt, cents)
    X_all = X_all.drop(columns=[c for c in X_all.columns if c.startswith("dkey_")])
    del raw_tr, raw_te, raw_all, kmat, kcnt, cents
    gc.collect()
    print(f"{NAME}: built clean NO-TE GPU frame {X_all.shape}", flush=True)

    test_rows = np.arange(n, n + nt)
    folds = list(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof_teacher = np.zeros(n)
    oof = np.zeros(n)
    test_m = np.zeros(nt)
    iters = []

    for k, (tr, va) in enumerate(folds):
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            oof_teacher[va] = z["teacher"]
            oof[va] = z["oof"]
            test_m += z["test_m"] / NF
            iters.extend(z["iters"].tolist())
            print(f"  fold {k + 1} (cached): student {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue

        p_te_k, t_oof_k = r2_fold_teacher(k)
        oof_teacher[va] = t_oof_k
        y_aug = np.concatenate([y.astype(np.float64), p_te_k])
        aug_rows = np.concatenate([tr, test_rows])
        w_aug = np.concatenate([np.ones(len(tr)), np.full(nt, W_PL)])

        dtr = xgb.DMatrix(X_all.iloc[aug_rows], label=y_aug[aug_rows], weight=w_aug, enable_categorical=True)
        dva = xgb.DMatrix(X_all.iloc[va], label=y[va], enable_categorical=True)
        dte = xgb.DMatrix(X_all.iloc[test_rows], enable_categorical=True)

        vm_s_sum = np.zeros(len(va))
        tm_fold = np.zeros(nt)
        f_iters = []
        for mseed, leaves, cs in SEEDS:
            params = {**BASE_XGB, "seed": mseed, "max_leaves": leaves, "colsample_bytree": cs}
            bst = xgb.train(
                params, dtr, num_boost_round=15000, evals=[(dva, "va")],
                early_stopping_rounds=250, verbose_eval=False,
            )
            it_b = bst.best_iteration + 1
            f_iters.append(it_b)
            vm_s_sum += bst.predict(dva, iteration_range=(0, it_b), output_margin=True) / len(SEEDS)
            tm_fold += bst.predict(dte, iteration_range=(0, it_b), output_margin=True) / len(SEEDS)
            del bst
            gc.collect()

        del dtr, dva, dte
        gc.collect()

        oof[va] = expit(vm_s_sum)
        test_m += tm_fold / NF
        iters.extend(f_iters)
        np.savez(ckpt, teacher=oof_teacher[va], oof=oof[va], test_m=tm_fold, iters=np.array(f_iters))
        print(
            f"  fold {k + 1}: student {roc_auc_score(y[va], oof[va]):.5f} "
            f"(teacher {roc_auc_score(y[va], oof_teacher[va]):.5f}, trees {f_iters}) [{time.time() - t0:.0f}s]",
            flush=True,
        )

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc = roc_auc_score(y, oof)
    print(f"{NAME}: CV AUC {auc:.5f} | mean trees {np.mean(iters):.0f} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), expit(test_m))

    p_te_calib = calibrated_stack_teacher()
    y_aug_full = np.concatenate([y.astype(np.float64), p_te_calib])
    aug_all = np.arange(n + nt)
    w_all = np.concatenate([np.ones(n), np.full(nt, W_PL)])
    dtr_all = xgb.DMatrix(X_all.iloc[aug_all], label=y_aug_full, weight=w_all, enable_categorical=True)
    dte_all = xgb.DMatrix(X_all.iloc[test_rows], enable_categorical=True)

    n_rounds = int(round(np.mean(iters) * 1.11))
    full_m = np.zeros(nt)
    for mseed, leaves, cs in SEEDS:
        params = {**BASE_XGB, "seed": mseed, "max_leaves": leaves, "colsample_bytree": cs}
        bst = xgb.train(params, dtr_all, num_boost_round=n_rounds)
        full_m += bst.predict(dte_all, iteration_range=(0, n_rounds), output_margin=True) / len(SEEDS)
        del bst
        gc.collect()
    del dtr_all, dte_all
    gc.collect()

    final_test = expit(full_m)
    np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), final_test)
    print(f"  full refit done ({n_rounds} trees x {len(SEEDS)} seeds)", flush=True)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: final_test}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(
        NAME, auc, np.std(fa), time.time() - t0,
        f"Clean NO-TE GPU XGB lg4/4/5 10f (raw+eng+cents+60cnt, 0 high-card dkey) R2 PL w={W_PL}, full refit {n_rounds}",
    )
    print("done", flush=True)
