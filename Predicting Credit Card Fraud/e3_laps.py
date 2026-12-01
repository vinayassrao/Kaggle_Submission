"""E3 (late submission) - pairwise forward selection with a bootstrap check, blended with the E2 stacker.

Pool: the E2 provenance-clean members (rank-logit). Inside every outer training fold:
  for each of 16 seeds: subsample (all frauds + 25% of non-frauds, seed-dependent), start from the best
  member, then repeatedly add the best single member OR pair of members (pairs among the 12 best single
  additions) to an equal-weight rank-logit average (with replacement). A step is accepted only if its
  AUC gain is positive in >= 27 of 30 Poisson-bootstrap resamples of the subsample. Stop at 40 distinct
  members, 60 steps, or the first rejected step. Weights are averaged over the 16 seeds.
Blend with the E2 C-bag stacker: s = w * rank(LAPS) + (1 - w) * rank(E2), w in {0.65, 0.80}; for outer
fold k, w is chosen on the pooled OOF of the other four folds (fold k's labels are never used).
Zone: merchant_risk_score < 12.8. Splits S42 + S7.
Gate (late_gate.py, control 0): the blend vs E2 C-bag. Writes submissions/e3_laps_blend.csv.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import HERE, SUB_DIR, load
from e2_stack import CS, clean_pool, fit_lr
from late_gate import SEED_MAIN, SEED_SECOND, _AUC, auc, compare, fold_ids, gate, r01_by_fold
from v59_meta_search import fast_auc_cols

OUT = os.path.join(HERE, "analysis", "late")
N_SEEDS, MAX_MEM, MAX_STEPS, TOP_PAIR, NEG_FRAC = 16, 40, 60, 12, 0.25
N_CHECK, NEED = 30, 27
WS = (0.65, 0.80)


def laps_one(X, pos, rng):
    M = X.shape[1]
    a0 = fast_auc_cols(X, pos)
    cnt = np.zeros(M); j = int(a0.argmax()); cnt[j] = 1
    S = X[:, j].astype(np.float64); best = a0[j]
    W = [rng.poisson(1.0, len(pos)).astype(np.float64) for _ in range(N_CHECK)]
    for _ in range(MAX_STEPS):
        n = cnt.sum()
        single = (S[:, None] * n + X) / (n + 1)
        a1 = fast_auc_cols(single, pos)
        top = np.argsort(-a1)[:TOP_PAIR]
        I, J = np.triu_indices(TOP_PAIR, 1)
        pair = (S[:, None] * n + X[:, top[I]] + X[:, top[J]]) / (n + 2)
        a2 = fast_auc_cols(pair, pos)
        if a2.max() > a1.max():
            k = int(a2.argmax()); add = [top[I[k]], top[J[k]]]; newS = pair[:, k]
        else:
            add = [int(a1.argmax())]; newS = single[:, add[0]]
        if len(set(np.flatnonzero(cnt)) | set(add)) > MAX_MEM:
            break
        A, B = _AUC(newS, pos.astype(int)), _AUC(S, pos.astype(int))
        wins = sum(A(w) > B(w) for w in W)
        if wins < NEED:
            break
        for a in add:
            cnt[a] += 1
        S = newS
    return cnt / cnt.sum()


def laps(Z, y, seeds=N_SEEDS):
    ws = []
    for s in range(seeds):
        rng = np.random.default_rng(1000 + s)
        keep = (y == 1) | (rng.random(len(y)) < NEG_FRAC)
        ws.append(laps_one(Z[keep], y[keep] == 1, rng))
    return np.mean(ws, 0)


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    names, Z, T = clean_pool(y)
    Z = Z.astype(np.float32)
    zb = train["merchant_risk_score"].to_numpy() < 12.8
    print(f"pool {len(names)} [{time.time() - t0:.0f}s]", flush=True)

    out = {}
    for seed in (SEED_MAIN, SEED_SECOND):
        folds = fold_ids(y, seed)
        p = os.path.join(OUT, f"e3_laps_oof_s{seed}.npy")
        if os.path.exists(p):
            lo = np.load(p)
        else:
            lo = np.zeros(len(y))
            for k in range(5):
                tr, va = folds != k, folds == k
                w = laps(Z[tr], y[tr])
                lo[va] = Z[va] @ w
                print(f"  seed {seed} fold {k}: {int((w > 0).sum())} members [{time.time() - t0:.0f}s]", flush=True)
            lo = r01_by_fold(lo, folds)
            np.save(p, lo)
        e2 = np.load(os.path.join(OUT, f"e2_oof_s{seed}.npy")) + 10.0 * zb  # undo zone, re-applied below
        blends = {w: r01_by_fold(w * lo + (1 - w) * e2, folds) for w in WS}
        chosen = np.zeros(len(y)); picks = []
        for k in range(5):
            o = folds != k
            wk = max(WS, key=lambda w: auc(blends[w][o], y[o]))
            picks.append(wk); chosen[folds == k] = blends[wk][folds == k]
        v = {"laps": lo, "e2": e2, "blend_nested": chosen, **{f"blend_{w}": b for w, b in blends.items()}}
        v = {kk: vv - 10.0 * zb for kk, vv in v.items()}
        out[seed] = (folds, v, picks)
        print(f"seed {seed}: " + "  ".join(f"{kk} {auc(vv, y):.6f}" for kk, vv in v.items()) + f" | nested picks {picks}", flush=True)

    (f42, s42, p42), (f7, s7, p7) = out[SEED_MAIN], out[SEED_SECOND]
    txt = {}
    for cand in ("blend_nested", "laps"):
        ok, t = gate(compare(s42[cand], s42["e2"], y, f42), compare(s7[cand], s7["e2"], y, f7, boot=False))
        txt[cand] = t
        print(f"gate {cand} vs E2 C-bag: {t}", flush=True)

    # full refit: LAPS on all rows, E2 C-bag on all rows; blend weight = majority of S42 nested picks
    w_full = laps(Z, y)
    sel = [(names[i], round(float(w_full[i]), 4)) for i in np.argsort(-w_full) if w_full[i] > 0]
    print(f"full LAPS: {len(sel)} members; top {sel[:10]}", flush=True)
    lt = (rankdata(T @ w_full) - 1) / (len(T) - 1)
    e2t = np.mean([(rankdata(fit_lr(Z.astype(np.float64), y, C)[0].decision_function(T)) - 1) / (len(T) - 1) for C in CS], 0)
    e2t = (rankdata(e2t) - 1) / (len(T) - 1)
    wf = max(set(p42), key=p42.count)
    t = wf * lt + (1 - wf) * e2t - 10.0 * (test["merchant_risk_score"].to_numpy() < 12.8)
    sub = pd.DataFrame({"id": test["id"].values, "is_fraud": rankdata(t) / len(t)})
    assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0
    sub.to_csv(os.path.join(SUB_DIR, "e3_laps_blend.csv"), index=False)
    with open(os.path.join(OUT, "e3_summary.json"), "w") as f:
        json.dump(dict(cv={str(s): {kk: auc(vv, y) for kk, vv in out[s][1].items()} for s in out},
                       picks={str(s): out[s][2] for s in out}, w_full=wf, members=sel, gate=txt), f, indent=1)
    print(f"wrote e3_laps_blend.csv (w={wf}) [{time.time() - t0:.0f}s]", flush=True)
