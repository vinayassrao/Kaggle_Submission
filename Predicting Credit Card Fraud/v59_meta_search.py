"""v59 - meta-learner search on the wide pool (pub_banks cached pool + our members), CPU only.

All variants are scored on the same 3 x 5-fold splits as v58 (seeds 43/44/45), with Z1-Z4 applied
to each out-of-fold prediction exactly as v58 does (zone rows pushed to the bottom of the ranking).
  a. LogReg C grid on rank-logit inputs (reference)
  b. Non-negative ridge (NNLS on the ridge normal equations)
  c. Greedy forward selection with replacement (hill-climbing on AUC) inside each outer fold
  d. Shallow LightGBM on the top-40 member logits (by |coef| of the fold's LogReg) + key raw features,
     early stopping on an inner 10% split of the outer training fold
  e. Rank average of the best of (a-c) with (d)
Per-split out-of-fold predictions are cached in analysis/v59/ so a rerun resumes.
Usage: python v59_meta_search.py [baseline_name_in_split_scores.json]
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common import FLAGS, HERE, OOF_DIR, load, log_result
from gate import check, load_scores, save_score, splits, zones
from v52_wide_fp import BASE51, load_local_member

CACHE = os.path.join(HERE, "analysis", "v59")
os.makedirs(CACHE, exist_ok=True)
EXTRA = ("v54_tabm_fp", "v56_r3_pl10_xgb_gpu", "v57_r3_pl10_lgb_tree73")
RAW = ["merchant_risk_score", "velocity_score", "amount_usd", "account_balance_usd",
       "hours_since_last_txn", "time_of_day_hour"]
LR_CS = (0.002, 0.005, 0.01, 0.02)
NN_LAMS = (0.0, 1e-3, 1e-2)
LGB_P = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=6, min_data_in_leaf=500,
             lambda_l2=30.0, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
             max_bin=255, verbosity=-1, num_threads=-1, seed=7)
r01 = lambda v: (rankdata(v) - 1) / (len(v) - 1)


def build_pool(y):
    z = np.load(os.path.join(HERE, "pub_banks", "cached_wide_pool.npz"))
    names = list(z["names"])
    cols = [z["Z_oof"].astype(np.float32)]
    for m in list(BASE51) + [m for m in EXTRA if os.path.exists(os.path.join(OOF_DIR, f"{m}_oof.npy"))]:
        zo, _ = load_local_member(m, y)
        names.append(f"our_{m}")
        cols.append(zo.astype(np.float32)[:, None])
    return names, np.hstack(cols)


def fast_auc_cols(S, pos):
    """AUC of every column of S (rows x cands) against boolean pos; ties ignored (continuous scores)."""
    order = S.argsort(0)
    r = np.empty(S.shape, np.float64)
    np.put_along_axis(r, order, np.arange(1, S.shape[0] + 1, dtype=np.float64)[:, None], axis=0)
    npos = pos.sum(); nneg = len(pos) - npos
    return (r[pos].sum(0) - npos * (npos + 1) / 2.0) / (npos * nneg)


def hill_climb(Ztr, ytr, max_steps=40, neg_frac=0.06, seed=0):
    rng = np.random.default_rng(seed)
    keep = (ytr == 1) | (rng.random(len(ytr)) < neg_frac)
    X, pos = Ztr[keep], ytr[keep] == 1
    w = np.zeros(X.shape[1])
    a0 = fast_auc_cols(X, pos)
    j = int(a0.argmax()); w[j] = 1; S = X[:, j].astype(np.float64); best = a0[j]
    for _ in range(max_steps):
        cand = (S[:, None] + X) / (w.sum() + 1.0)
        a = fast_auc_cols(cand, pos)
        j = int(a.argmax())
        if a[j] - best < 1e-7:
            break
        best = a[j]; w[j] += 1; S = S + X[:, j]
    return w / w.sum()


def nn_ridge(Ztr, ytr, lam):
    mu, ym = Ztr.mean(0), ytr.mean()
    Xc = (Ztr - mu).astype(np.float64)
    G = Xc.T @ Xc / len(ytr)
    c = Xc.T @ (ytr - ym) / len(ytr)
    G[np.diag_indices_from(G)] += lam + 1e-9
    L = cholesky(G, lower=True)
    w, _ = nnls(L.T, solve_triangular(L, c, lower=True))
    return w


def lgb_meta(Xtr, ytr, Xva):
    a, b = train_test_split(np.arange(len(ytr)), test_size=0.10, stratify=ytr, random_state=11)
    dtr = lgb.Dataset(Xtr[a], ytr[a]); dva = lgb.Dataset(Xtr[b], ytr[b], reference=dtr)
    bst = lgb.train(LGB_P, dtr, num_boost_round=5000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(200, verbose=False)])
    return bst.predict(Xva, num_iteration=bst.best_iteration, raw_score=True), bst.best_iteration


if __name__ == "__main__":
    t0 = time.time()
    base_name = sys.argv[1] if len(sys.argv) > 1 else "v55_ref_lr_C0.01_z14"
    train, test, y = load()
    n = len(y)
    names, Z = build_pool(y)
    print(f"Pool {Z.shape[1]} members ({time.time() - t0:.0f}s)", flush=True)
    raw = np.column_stack([train[c].to_numpy(np.float32) for c in RAW]
                          + [(train[FLAGS].sum(1).to_numpy() + (train["cvv_retry_count"].to_numpy() > 0)
                              + (train["prior_disputes"].to_numpy() > 0)).astype(np.float32)])
    z14 = zones(train, FLAGS)
    yf = y.astype(np.float64)

    variants = [f"a_lr_C{C}" for C in LR_CS] + [f"b_nn_lam{l}" for l in NN_LAMS] + ["c_hill", "d_lgb"]
    res = {v: [] for v in variants}
    for si, sp in enumerate(splits(y)):
        path = os.path.join(CACHE, f"split{si}.npz")
        if os.path.exists(path):
            P = dict(np.load(path))
        else:
            P = {v: np.zeros(n) for v in variants}
            for fi, (tr, va) in enumerate(sp):
                Ztr, Zva = Z[tr], Z[va]
                coef_ref = None
                for C in LR_CS:
                    lr = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(Ztr, y[tr])
                    P[f"a_lr_C{C}"][va] = lr.decision_function(Zva)
                    if C == 0.01:
                        coef_ref = lr.coef_[0]
                for lam in NN_LAMS:
                    P[f"b_nn_lam{lam}"][va] = Zva @ nn_ridge(Ztr, yf[tr], lam)
                w = hill_climb(Ztr, y[tr], seed=fi)
                P["c_hill"][va] = Zva @ w
                top = np.argsort(-np.abs(coef_ref))[:40]
                Xtr = np.hstack([Ztr[:, top], raw[tr]]); Xva = np.hstack([Zva[:, top], raw[va]])
                P["d_lgb"][va], it = lgb_meta(Xtr, y[tr], Xva)
                del Ztr, Zva, Xtr, Xva
                print(f"  split {si} fold {fi}: hill members {int((w > 0).sum())}, lgb iters {it} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
            # rank within each outer validation fold, as v58 does, before zones and averaging
            for v in variants:
                o = np.zeros(n)
                for _, va in sp:
                    o[va] = r01(P[v][va])
                P[v] = o
            np.savez(path, **P)
        for v in variants:
            adj = P[v].copy(); adj[z14] -= 10.0
            res[v].append(roc_auc_score(y, adj))
        print(f"split {si}: " + ", ".join(f"{v} {res[v][-1]:.6f}" for v in variants), flush=True)

    # e: rank average of the best (by mean) of a-c with d, on each split
    best_ac = max([v for v in variants if v[0] in "abc"], key=lambda v: np.mean(res[v]))
    res["e_avg"] = []
    for si in range(3):
        P = dict(np.load(os.path.join(CACHE, f"split{si}.npz")))
        for wd in (0.5,):
            o = r01(P[best_ac]) * (1 - wd) + r01(P["d_lgb"]) * wd
            o[z14] -= 10.0
            res["e_avg"].append(roc_auc_score(y, o))

    scores = load_scores()
    base = scores.get(base_name)
    print(f"\nbaseline {base_name}: {base}", flush=True)
    print(f"best of a-c: {best_ac}", flush=True)
    for v, s in res.items():
        save_score(f"v59_{v}_z14", s)
        line = f"  {v:14s} mean {np.mean(s):.6f} splits {[round(x, 6) for x in s]}"
        if base is not None:
            ok, txt = check(s, base)
            line += f" | {txt}"
        print(line, flush=True)
        log_result(f"v59_{v}", float(np.mean(s)), float(np.std(s)), 0,
                   f"meta search {Z.shape[1]}m + Z1-4; splits {[round(x, 6) for x in s]}"
                   + (f"; gate vs {base_name}: {'PASS' if check(s, base)[0] else 'FAIL'}" if base is not None else ""))
    print(f"done [{time.time() - t0:.0f}s]", flush=True)
