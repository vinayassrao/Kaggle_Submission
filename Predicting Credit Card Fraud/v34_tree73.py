"""v34 - 10-fold GLM-boost LightGBM with N_TREE_KEYS=73 (passing all 13 GLM_PAIRS TE/counts to trees).
Runs 2 seeds (0:42:20 and 2:2026:100) on StratifiedKFold(10, shuffle=True, random_state=42) + full refit,
following the exact v16_glm_boost.py / v17b protocol.
"""
import os
import time
import warnings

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

warnings.filterwarnings("ignore")

NAME = "v34_glm_lgb10_tree73"
NF = 10
SEEDS = [(0, 42, 20.0), (2, 2026, 100.0)]
N_TREE = 73

train, test, y = load()
n = len(train)
raw_tr, raw_te = raw_features(train, test)
raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
gbase = glm_base_matrix(train, test)
test_rows = np.arange(n, n + len(test))

LGB_P = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=4, min_child_samples=100,
             feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
             verbosity=-1, num_threads=-1)


def tree_frame73(rows, E):
    df = raw_all.iloc[rows].reset_index(drop=True)
    extra = pd.DataFrame({
        **{f"cents_{c}": cents[rows, j] for j, c in enumerate(FLOATS)},
        **{f"te_{knames[j]}": E[:, j] for j in range(N_TREE)},
        **{f"cnt_{knames[j]}": kcnt[rows, j] for j in range(N_TREE)},
    })
    return pd.concat([df, extra], axis=1)


def glm_offsets(a_rows, Ea, Eb, Et, b_rows):
    sc = StandardScaler().fit(safe_logit(Ea))
    Xa = np.hstack([sc.transform(safe_logit(Ea)), gbase[a_rows]])
    m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa, y[a_rows])
    ga = m.decision_function(Xa)
    gt = m.decision_function(np.hstack([sc.transform(safe_logit(Et)), gbase[n:]]))
    gb = m.decision_function(np.hstack([sc.transform(safe_logit(Eb)), gbase[b_rows]])) if Eb is not None else None
    return ga, gb, gt


if __name__ == "__main__":
    folds = list(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof = np.zeros(n); glm_oof = np.zeros(n); test_m = np.zeros(len(test)); iters = []; t0 = time.time()
    for k, (tr, va) in enumerate(folds):
        vm_sum = np.zeros(len(va)); gb_sum = np.zeros(len(va))
        for teseed, mseed, smooth in SEEDS:
            Ea, Eb, Et = encode_keys(kmat, ncat, y, n, tr, va, smooth=smooth, teseed=teseed)
            ga, gb, gt = glm_offsets(tr, Ea, Eb, Et, va)
            Xa = tree_frame73(tr, Ea)
            Xb = tree_frame73(va, Eb)
            Xt = tree_frame73(test_rows, Et)
            dtr = lgb.Dataset(Xa, y[tr], init_score=ga)
            dva = lgb.Dataset(Xb, y[va], init_score=gb, reference=dtr)
            bst = lgb.train({**LGB_P, "seed": mseed}, dtr, 30000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(300, verbose=False)])
            it = bst.best_iteration
            vm = bst.predict(Xb, raw_score=True, num_iteration=it) + gb
            tm = bst.predict(Xt, raw_score=True, num_iteration=it) + gt
            vm_sum += vm / len(SEEDS); gb_sum += gb / len(SEEDS); test_m += tm / (len(SEEDS) * NF); iters.append(it)
            print(f"  fold {k + 1} seed ({teseed},{mseed},m{smooth:g}): GLM {roc_auc_score(y[va], gb):.5f} -> boost {roc_auc_score(y[va], vm):.5f} ({it} trees)", flush=True)
        oof[va] = expit(vm_sum); glm_oof[va] = expit(gb_sum)
        print(f"  fold {k + 1}: AUC {roc_auc_score(y[va], oof[va]):.5f}  (GLM {roc_auc_score(y[va], glm_oof[va]):.5f})  {time.time() - t0:.0f}s", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc, gauc = roc_auc_score(y, oof), roc_auc_score(y, glm_oof)
    print(f"{NAME}: CV AUC {auc:.5f} | GLM alone {gauc:.5f} | folds {np.round(fa, 5)} | mean trees {np.mean(iters):.0f} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_glm_oof.npy"), glm_oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), expit(test_m))

    # Full-data refit
    n_rounds = int(round(np.mean(iters) * 1.11)); full_m = np.zeros(len(test))
    for teseed, mseed, smooth in SEEDS:
        Ea, _, Et = encode_keys(kmat, ncat, y, n, None, None, smooth=smooth, teseed=teseed)
        ga, _, gt = glm_offsets(np.arange(n), Ea, None, Et, None)
        Xa = tree_frame73(np.arange(n), Ea)
        Xt = tree_frame73(test_rows, Et)
        bst = lgb.train({**LGB_P, "seed": mseed}, lgb.Dataset(Xa, y, init_score=ga), n_rounds)
        full_m += (bst.predict(Xt, raw_score=True, num_iteration=n_rounds) + gt) / len(SEEDS)
    final_test = expit(full_m)
    np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), final_test)
    print(f"  full refit done ({n_rounds} trees x {len(SEEDS)} seeds)", flush=True)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: final_test}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(NAME, auc, np.std(fa), time.time() - t0,
               f"GLM-boost lgb 10-fold, seeds 0:42:20,2:2026:100, 73 TE keys + 13 pairs to trees (GLM alone {gauc:.5f}), full refit")
