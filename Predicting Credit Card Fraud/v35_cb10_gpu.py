"""v35b - 10-fold GLM-boost CatBoost on GPU (E:\\envs\\kaggle\\Scripts\\python.exe).
Uses depth=4 oblivious trees starting from GLM log-odds (baseline) on all 73 TE/count keys + native categoricals.
Runs 2 seeds (0:42:20 and 2:2026:100) + full-data refit.
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")

import catboost as cb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import CATS, DATA, OOF_DIR, SUB_DIR, TARGET, load, log_result, raw_features
from fe_keys import FLOATS, build_key_store, encode_keys, glm_base_matrix, safe_logit

NAME = "v35_cb10_gpu"
NF = 10
SEEDS = [(0, 42, 20.0), (2, 2026, 100.0)]

train, test, y = load()
n = len(train)
raw_tr, raw_te = raw_features(train, test)
raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
for c in CATS:
    raw_all[c] = raw_all[c].astype(str)
knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
gbase = glm_base_matrix(train, test)
test_rows = np.arange(n, n + len(test))


def tree_df(rows, E):
    df = raw_all.iloc[rows].reset_index(drop=True)
    extra = pd.DataFrame({
        **{f"cents_{c}": cents[rows, j] for j, c in enumerate(FLOATS)},
        **{f"te_{knames[j]}": E[:, j] for j in range(73)},
        **{f"cnt_{knames[j]}": kcnt[rows, j] for j in range(73)},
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
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            oof[va] = z["oof"]; glm_oof[va] = z["glm"]; test_m += z["test_m"] / NF; iters.extend(z["iters"].tolist())
            print(f"  fold {k + 1} (cached): AUC {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue
        vm_sum = np.zeros(len(va)); gb_sum = np.zeros(len(va)); tm_fold = np.zeros(len(test)); f_iters = []
        for teseed, mseed, smooth in SEEDS:
            Ea, Eb, Et = encode_keys(kmat, ncat, y, n, tr, va, smooth=smooth, teseed=teseed)
            ga, gb, gt = glm_offsets(tr, Ea, Eb, Et, va)
            Xa, Xb, Xt = tree_df(tr, Ea), tree_df(va, Eb), tree_df(test_rows, Et)
            ptr = cb.Pool(Xa, y[tr], cat_features=CATS, baseline=ga)
            pva = cb.Pool(Xb, y[va], cat_features=CATS, baseline=gb)
            pte = cb.Pool(Xt, cat_features=CATS, baseline=gt)
            cm = cb.CatBoostClassifier(iterations=15000, learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
                                       eval_metric="AUC", od_type="Iter", od_wait=400, task_type="GPU",
                                       random_seed=mseed, verbose=False)
            cm.fit(ptr, eval_set=pva, use_best_model=True)
            it = cm.get_best_iteration()
            vm = cm.predict(pva, prediction_type="RawFormulaVal")
            tm = cm.predict(pte, prediction_type="RawFormulaVal")
            vm_sum += vm / len(SEEDS); gb_sum += gb / len(SEEDS); tm_fold += tm / len(SEEDS); f_iters.append(it)
            print(f"  fold {k + 1} seed ({teseed},{mseed},m{smooth:g}): GLM {roc_auc_score(y[va], gb):.5f} -> CB {roc_auc_score(y[va], vm):.5f} ({it} trees)", flush=True)
        oof[va] = expit(vm_sum); glm_oof[va] = expit(gb_sum); test_m += tm_fold / NF; iters.extend(f_iters)
        np.savez(ckpt, oof=oof[va], glm=glm_oof[va], test_m=tm_fold, iters=np.array(f_iters))
        print(f"  fold {k + 1}: AUC {roc_auc_score(y[va], oof[va]):.5f}  {time.time() - t0:.0f}s", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc, gauc = roc_auc_score(y, oof), roc_auc_score(y, glm_oof)
    print(f"{NAME}: CV AUC {auc:.5f} | GLM alone {gauc:.5f} | folds {np.round(fa, 5)} | mean trees {np.mean(iters):.0f} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_glm_oof.npy"), glm_oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), expit(test_m))

    n_rounds = int(round(np.mean(iters) * 1.11)); full_m = np.zeros(len(test))
    for teseed, mseed, smooth in SEEDS:
        Ea, _, Et = encode_keys(kmat, ncat, y, n, None, None, smooth=smooth, teseed=teseed)
        ga, _, gt = glm_offsets(np.arange(n), Ea, None, Et, None)
        ptr = cb.Pool(tree_df(np.arange(n), Ea), y, cat_features=CATS, baseline=ga)
        pte = cb.Pool(tree_df(test_rows, Et), cat_features=CATS, baseline=gt)
        cm = cb.CatBoostClassifier(iterations=n_rounds, learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
                                   task_type="GPU", random_seed=mseed, verbose=False)
        cm.fit(ptr)
        full_m += cm.predict(pte, prediction_type="RawFormulaVal") / len(SEEDS)
    final_test = expit(full_m)
    np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), final_test)
    print(f"  full refit done ({n_rounds} trees x {len(SEEDS)} seeds)", flush=True)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: final_test}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(NAME, auc, np.std(fa), time.time() - t0,
               f"GLM-boost CatBoost GPU 10-fold, depth 4, seeds 0:42:20,2:2026:100, 73 TE keys + 13 pairs (GLM {gauc:.5f}), full refit")
