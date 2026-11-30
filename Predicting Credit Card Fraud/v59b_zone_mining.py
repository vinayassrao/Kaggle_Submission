"""v59b - validated mining of extra structural zero-fraud zones (on top of Z1-Z4).

Within each outer fold of the 3 x 5-fold splits:
  - mine zones on the outer TRAINING part only: shallow trees on raw features (rows outside Z1-Z4),
    many random feature subsets; keep leaves with 0 frauds and >= MIN_ROWS training rows;
  - push the outer VALIDATION rows that fall in a kept leaf to the bottom of the stack ranking
    (as Z1-Z4 does) and score.
So a zone is never scored on the rows it was found on. Base predictions are the cached per-split
out-of-fold stack predictions from v59 (analysis/v59/split{s}.npz, variant given on the command line).
For the test set, zones are mined on the full train and kept only if every leaf has 0 frauds and
>= MIN_ROWS rows in EVERY outer training fold of all 3 splits; the rule set is saved for v60.
Usage: python v59b_zone_mining.py [variant] [baseline_name]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from common import FLAGS, HERE, load, log_result
from gate import check, load_scores, save_score, splits, zones

MIN_ROWS = 2000
N_TREES = 60
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour",
       "day_of_week", "merchant_risk_score", "prior_disputes"]
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS_ALL = list(FLAGS)


def feature_frame(df, cat_maps):
    X = df[NUM].astype(np.float64).copy()
    for c in FLAGS_ALL:
        X[c] = df[c].astype(int)
    for c in CATS:
        X[c] = df[c].map(cat_maps[c]).astype(np.float64)
    X["flag_count"] = df[FLAGS].astype(int).sum(1)
    return X


def mine(X, y, seed):
    """Return list of leaves; each leaf is a list of (col, op, thr) conditions."""
    rng = np.random.default_rng(seed)
    cols = list(X.columns)
    out = []
    for t in range(N_TREES):
        feats = list(rng.choice(cols, size=4, replace=False))
        depth = int(rng.integers(2, 5))
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_ROWS, class_weight={0: 1, 1: 50},
                                      random_state=int(rng.integers(1 << 30))).fit(X[feats].to_numpy(), y)
        tr_ = tree.tree_
        leaf_id = tree.apply(X[feats].to_numpy())
        stack = [(0, [])]
        while stack:
            node, conds = stack.pop()
            if tr_.children_left[node] == -1:
                m = leaf_id == node
                if m.sum() >= MIN_ROWS and y[m].sum() == 0:
                    out.append(conds)
                continue
            f, thr = feats[tr_.feature[node]], float(tr_.threshold[node])
            stack.append((tr_.children_left[node], conds + [(f, "<=", thr)]))
            stack.append((tr_.children_right[node], conds + [(f, ">", thr)]))
    return out


def leaf_mask(X, conds):
    m = np.ones(len(X), bool)
    for f, op, thr in conds:
        v = X[f].to_numpy()
        m &= (v <= thr) if op == "<=" else (v > thr)
    return m


if __name__ == "__main__":
    t0 = time.time()
    variant = sys.argv[1] if len(sys.argv) > 1 else "a_lr_C0.01"
    base_name = sys.argv[2] if len(sys.argv) > 2 else f"v59_{variant}_z14"
    train, test, y = load()
    cat_maps = {c: {k: i for i, k in enumerate(sorted(pd.concat([train[c], test[c]]).astype(str).unique()))} for c in CATS}
    train[CATS] = train[CATS].astype(str); test[CATS] = test[CATS].astype(str)
    X = feature_frame(train, cat_maps)
    z14 = zones(train, FLAGS)
    res_base, res_new, n_zone = [], [], []
    for si, sp in enumerate(splits(y)):
        P = np.load(os.path.join(HERE, "analysis", "v59", f"split{si}.npz"))[variant].copy()
        P[z14] -= 10.0
        newz = np.zeros(len(y), bool)
        for fi, (tr, va) in enumerate(sp):
            trz = tr[~z14[tr]]
            leaves = mine(X.iloc[trz].reset_index(drop=True), y[trz], seed=100 * si + fi)
            Xva = X.iloc[va]
            hit = np.zeros(len(va), bool)
            for conds in leaves:
                hit |= leaf_mask(Xva, conds)
            newz[va] = hit & ~z14[va]
            print(f"  split {si} fold {fi}: {len(leaves)} zero-fraud leaves, {int(newz[va].sum())} new val rows "
                  f"({int(y[va][newz[va]].sum())} frauds) [{time.time() - t0:.0f}s]", flush=True)
        adj = P.copy(); adj[newz] -= 10.0
        res_base.append(roc_auc_score(y, P)); res_new.append(roc_auc_score(y, adj)); n_zone.append(int(newz.sum()))
        print(f"split {si}: Z1-4 {res_base[-1]:.6f} -> +new zones {res_new[-1]:.6f} "
              f"({n_zone[-1]} rows, {int(y[newz].sum())} frauds)", flush=True)

    base = load_scores().get(base_name, res_base)
    ok, txt = check(res_new, base)
    print(f"GATE new zones on {variant} vs {base_name}: {txt}", flush=True)
    save_score(f"v59b_zones_{variant}_z14", res_new)
    log_result(f"v59b_zones_{variant}", float(np.mean(res_new)), float(np.std(res_new)), time.time() - t0,
               f"validated zero-fraud tree zones on top of Z1-4 ({np.mean(n_zone):.0f} rows/split); splits "
               f"{[round(x, 6) for x in res_new]}; gate vs {base_name}: {'PASS' if ok else 'FAIL'}")

    # zones for the test set: mined on full train, kept only if stable in every outer training fold
    keep_rows = ~z14
    leaves = mine(X[keep_rows].reset_index(drop=True), y[keep_rows], seed=999)
    stable = []
    for conds in leaves:
        m = leaf_mask(X, conds) & ~z14
        good = True
        for sp in splits(y):
            for tr, _ in sp:
                mt = m[tr]
                if mt.sum() < MIN_ROWS or y[tr][mt].sum() > 0:
                    good = False; break
            if not good:
                break
        if good:
            stable.append(conds)
    Xt = feature_frame(test, cat_maps)
    zt = np.zeros(len(test), bool)
    for conds in stable:
        zt |= leaf_mask(Xt, conds)
    zt &= ~zones(test, FLAGS)
    with open(os.path.join(HERE, "analysis", "v59b_zones.json"), "w") as f:
        json.dump({"passed_gate": bool(ok), "leaves": stable, "n_test_rows": int(zt.sum())}, f, indent=1)
    np.save(os.path.join(HERE, "analysis", "v59b_zones_test.npy"), zt)
    print(f"stable full-train leaves {len(stable)} of {len(leaves)}; test rows in new zones {int(zt.sum())}", flush=True)
    print(f"done [{time.time() - t0:.0f}s]", flush=True)
