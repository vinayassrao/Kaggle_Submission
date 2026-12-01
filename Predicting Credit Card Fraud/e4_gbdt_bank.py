"""E4 (late submission) - a bank of cheap GBDT variants folded into group-average columns.

Split: StratifiedKFold(5, shuffle=True, random_state=42) (S42), the same as every E2 member.
Inputs per fold: raw 24 + 6 cents + 73 in-fold target encodings (fe_keys.encode_keys: inner 5-fold
cross-fitting on the training rows) + 73 key counts.
Grid (24 groups x 2 seeds = 48 models per fold):
  depth  in {1, 2, 3, 4}            XGBoost GPU, lr 0.06, subsample 0.8, colsample 0.5
  smooth in {10, 30, 100}           target-encoding smoothing
  init   in {plain, glm}            glm = boosted from an in-fold GLM's logit (base_margin)
  seed   in {0, 1}                  target-encoding inner-split seed and model seed
Rounds: early stopping on an inner 10% stratified split of the TRAINING fold (never the scored fold);
the validation fold and test are predicted at that iteration. Test = mean of the 5 fold models.
Group column = mean rank-logit of its 2 seeds. Checkpoints: analysis/late/e4/fold{k}.npz (resumes).
Usage: python e4_gbdt_bank.py [pilot]
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import HERE, load, raw_features
from fe_keys import FLOATS, build_key_store, encode_keys, glm_base_matrix, rank_logit, safe_logit
from late_gate import fold_ids

warnings.filterwarnings("ignore")
OUT = os.path.join(HERE, "analysis", "late", "e4")
os.makedirs(OUT, exist_ok=True)
N_TREE = 73
DEPTHS, SMOOTHS, INITS, SEEDS = (1, 2, 3, 4), (10.0, 30.0, 100.0), ("plain", "glm"), (0, 1)
PILOT = len(sys.argv) > 1 and sys.argv[1] == "pilot"
if PILOT:
    DEPTHS, SMOOTHS, INITS, SEEDS = (2,), (30.0,), ("plain", "glm"), (0,)


def mname(d, s, i, sd):
    return f"d{d}_s{int(s)}_{i}_r{sd}"


def gname(d, s, i):
    return f"e4_d{d}_s{int(s)}_{i}"


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n = len(train)
    raw_tr, raw_te = raw_features(train, test)
    raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
    knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
    gbase = glm_base_matrix(train, test)
    test_rows = np.arange(n, n + len(test))
    folds = fold_ids(y, 42)

    def frame(rows, E):
        df = raw_all.iloc[rows].reset_index(drop=True)
        extra = pd.DataFrame({**{f"cents_{c}": cents[rows, j] for j, c in enumerate(FLOATS)},
                              **{f"te_{knames[j]}": E[:, j] for j in range(N_TREE)},
                              **{f"cnt_{knames[j]}": kcnt[rows, j] for j in range(N_TREE)}})
        return pd.concat([df, extra], axis=1)

    def glm(a_rows, Ea, Eb, Et, b_rows):
        sc = StandardScaler().fit(safe_logit(Ea))
        Xa = np.hstack([sc.transform(safe_logit(Ea)), gbase[a_rows]])
        m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa, y[a_rows])
        return (m.decision_function(Xa), m.decision_function(np.hstack([sc.transform(safe_logit(Eb)), gbase[b_rows]])),
                m.decision_function(np.hstack([sc.transform(safe_logit(Et)), gbase[n:]])))

    for k in range(1 if PILOT else 5):
        ck = os.path.join(OUT, f"fold{k}{'_pilot' if PILOT else ''}.npz")
        if os.path.exists(ck):
            print(f"fold {k}: checkpoint exists, skip", flush=True)
            continue
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        # inner early-stopping split of the training fold (positions within tr)
        fit_i, es_i = train_test_split(np.arange(len(tr)), test_size=0.10, stratify=y[tr], random_state=100 + k)
        res = {}
        for s in SMOOTHS:
            for sd in SEEDS:
                Ea, Eb, Et = encode_keys(kmat, ncat, y, n, tr, va, smooth=s, teseed=sd, n_cols=N_TREE)
                ga, gb, gt = glm(tr, Ea, Eb, Et, va)
                Xa, Xb, Xt = frame(tr, Ea), frame(va, Eb), frame(test_rows, Et)
                for init in INITS:
                    za, zb, zt = (ga, gb, gt) if init == "glm" else (None, None, None)
                    sl = lambda v, idx: None if v is None else v[idx]
                    dfit = xgb.QuantileDMatrix(Xa.iloc[fit_i], y[tr][fit_i], base_margin=sl(za, fit_i), enable_categorical=True, max_bin=256)
                    des = xgb.DMatrix(Xa.iloc[es_i], y[tr][es_i], base_margin=sl(za, es_i), enable_categorical=True)
                    dva = xgb.DMatrix(Xb, base_margin=zb, enable_categorical=True)
                    dte = xgb.DMatrix(Xt, base_margin=zt, enable_categorical=True)
                    for d in DEPTHS:
                        p = dict(objective="binary:logistic", eval_metric="auc", device="cuda", tree_method="hist",
                                 max_depth=d, learning_rate=0.06, subsample=0.8, colsample_bytree=0.5,
                                 min_child_weight=20, reg_lambda=1.0, max_cat_to_onehot=1, seed=1000 * sd + 10 * d + k)
                        bst = xgb.train(p, dfit, 6000, evals=[(des, "inner")], early_stopping_rounds=200, verbose_eval=False)
                        it = (0, bst.best_iteration + 1)
                        pv = bst.predict(dva, iteration_range=it, output_margin=True)
                        pt = bst.predict(dte, iteration_range=it, output_margin=True)
                        res[mname(d, s, init, sd)] = pv.astype(np.float32)
                        res[mname(d, s, init, sd) + "__test"] = pt.astype(np.float32)
                        print(f"  fold {k} {mname(d, s, init, sd)}: AUC {roc_auc_score(y[va], pv):.5f} "
                              f"({it[1]} trees) [{time.time() - t0:.0f}s]", flush=True)
                    del dfit, des, dva, dte
                del Xa, Xb, Xt
        np.savez(ck, va=va, **res)
        print(f"fold {k} saved [{time.time() - t0:.0f}s]", flush=True)

    if PILOT:
        sys.exit(0)
    # assemble group columns: OOF (S42) and test, rank-logit, mean over seeds
    F = [dict(np.load(os.path.join(OUT, f"fold{k}.npz"))) for k in range(5)]
    oof_cols, te_cols, names = [], [], []
    for d in DEPTHS:
        for s in SMOOTHS:
            for init in INITS:
                o_s, t_s = [], []
                for sd in SEEDS:
                    m = mname(d, s, init, sd)
                    o = np.zeros(n); t = np.zeros(len(test))
                    for f in F:
                        o[f["va"]] = f[m]; t += f[m + "__test"] / 5
                    print(f"{m}: OOF AUC {roc_auc_score(y, o):.5f}", flush=True)
                    o_s.append(rank_logit(o)); t_s.append(rank_logit(t))
                oof_cols.append(np.mean(o_s, 0)); te_cols.append(np.mean(t_s, 0)); names.append(gname(d, s, init))
                print(f"  group {names[-1]}: OOF AUC {roc_auc_score(y, oof_cols[-1]):.5f}", flush=True)
    np.savez(os.path.join(OUT, "groups.npz"), names=np.array(names), Z_oof=np.column_stack(oof_cols).astype(np.float32),
             Z_test=np.column_stack(te_cols).astype(np.float32))
    print(f"saved {len(names)} group columns [{time.time() - t0:.0f}s]", flush=True)
