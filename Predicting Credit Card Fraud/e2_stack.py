"""E2 (late submission) - provenance-clean stack.

Pool: the members kept by e2_provenance.py (S42 5-fold, not early-stopped on the scored fold, no stacks).
Stacker: logistic regression on rank-logit members, solved to convergence (newton-cholesky, tol 1e-10;
the gradient norm of the penalised objective is checked after every fit), averaged over
C in {0.003, 0.01, 0.03, 0.1, 0.3, 1} ("C-bag": each C's fold scores ranked, then averaged).
Zones: only merchant_risk_score < 12.8 (E1 (b), the only zone variant that passed in-fold).
Scored on S42 and S7. Reports: each single C, the C-bag, and the v55 rebuild for reference
(v55's CV includes leaky members, so the gap is not a like-for-like gain).
Writes submissions/e2_clean_cbag.csv and analysis/late/e2_oof_s{seed}.npy.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from common import HERE, OOF_DIR, SUB_DIR, load
from late_gate import SEED_MAIN, SEED_SECOND, auc, compare, fold_ids, gate, r01_by_fold
from v52_wide_fp import load_local_member

OUT = os.path.join(HERE, "analysis", "late")
CS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def clean_pool(y):
    prov = pd.read_csv(os.path.join(OUT, "e2_provenance.csv"))
    keep = prov.loc[prov["keep"], "member"].tolist()
    z = np.load(os.path.join(HERE, "pub_banks", "cached_wide_pool.npz"))
    names = list(z["names"])
    idx = [names.index(m) for m in keep if not m.startswith("our_")]
    Zo, Zt = [z["Z_oof"][:, idx].astype(np.float64)], [z["Z_test"][:, idx].astype(np.float64)]
    out_names = [names[i] for i in idx]
    for m in keep:
        if m.startswith("our_"):
            a, b = load_local_member(m[4:], y)
            Zo.append(a[:, None]); Zt.append(b[:, None]); out_names.append(m)
    return out_names, np.hstack(Zo), np.hstack(Zt)


def fit_lr(X, y, C):
    lr = LogisticRegression(C=C, solver="newton-cholesky", tol=1e-10, max_iter=1000).fit(X, y)
    # gradient of C * sum(logloss) + 0.5 ||w||^2 (sklearn's objective), scaled per row
    p = expit(lr.decision_function(X))
    g = np.r_[C * X.T @ (p - y) + lr.coef_[0], C * np.sum(p - y)] / (C * len(y))
    return lr, float(np.abs(g).max()), int(lr.n_iter_[0])


def stack_oofs(Z, y, folds):
    raw = {C: np.zeros(len(y)) for C in CS}
    worst = 0.0
    for k in range(5):
        tr, va = folds != k, folds == k
        for C in CS:
            lr, gmax, it = fit_lr(Z[tr], y[tr], C)
            worst = max(worst, gmax)
            raw[C][va] = lr.decision_function(Z[va])
    ranked = {C: r01_by_fold(v, folds) for C, v in raw.items()}
    ranked["cbag"] = r01_by_fold(np.mean([ranked[C] for C in CS], 0), folds)
    return ranked, worst


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    names, Z, T = clean_pool(y)
    print(f"clean pool: {len(names)} members [{time.time() - t0:.0f}s]", flush=True)
    mrs, tmrs = train["merchant_risk_score"].to_numpy(), test["merchant_risk_score"].to_numpy()
    zb = mrs < 12.8

    res, oof = {}, {}
    for seed in (SEED_MAIN, SEED_SECOND):
        folds = fold_ids(y, seed)
        P, worst = stack_oofs(Z, y, folds)
        print(f"seed {seed}: max |grad| over all fits {worst:.2e}", flush=True)
        oof[seed] = (folds, {k: v - 10.0 * zb for k, v in P.items()})
        np.save(os.path.join(OUT, f"e2_oof_s{seed}.npy"), oof[seed][1]["cbag"])
        res[seed] = {str(k): auc(v, y) for k, v in oof[seed][1].items()}
        print(f"seed {seed} (+mrs<12.8): " + "  ".join(f"C{k} {v:.6f}" for k, v in res[seed].items()), flush=True)

    # v55 rebuild, same zone, for reference
    ref = {}
    for seed in (SEED_MAIN, SEED_SECOND):
        o = np.load(os.path.join(OUT, f"v55_stack_oof_s{seed}.npy")) - 10.0 * zb
        ref[seed] = o
        print(f"v55 rebuild (+mrs<12.8) seed {seed}: {auc(o, y):.6f}", flush=True)

    best_single = max(CS, key=lambda C: res[SEED_MAIN][str(C)])
    f42, s42 = oof[SEED_MAIN]; f7, s7 = oof[SEED_SECOND]
    ok, txt = gate(compare(s42["cbag"], s42[best_single], y, f42), compare(s7["cbag"], s7[best_single], y, f7, boot=False))
    print(f"gate C-bag vs best single C ({best_single}): {txt}", flush=True)
    ok2, txt2 = gate(compare(s42["cbag"], ref[SEED_MAIN], y, f42), compare(s7["cbag"], ref[SEED_SECOND], y, f7, boot=False))
    print(f"gate C-bag clean vs v55 rebuild (leaky CV, reference only): {txt2}", flush=True)

    # full refit, test
    preds = []
    for C in CS:
        lr, gmax, it = fit_lr(Z, y, C)
        print(f"full fit C={C}: iters {it}, max |grad| {gmax:.2e}", flush=True)
        preds.append((rankdata(lr.decision_function(T)) - 1) / (len(T) - 1))
    t = np.mean(preds, 0) - 10.0 * (tmrs < 12.8)
    sub = pd.DataFrame({"id": test["id"].values, "is_fraud": rankdata(t) / len(t)})
    assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0
    sub.to_csv(os.path.join(SUB_DIR, "e2_clean_cbag.csv"), index=False)
    with open(os.path.join(OUT, "e2_summary.json"), "w") as f:
        json.dump(dict(n_members=len(names), members=names, cv=res, best_single=best_single,
                       gate_cbag_vs_single=txt, gate_vs_v55=txt2), f, indent=1)
    print(f"wrote e2_clean_cbag.csv [{time.time() - t0:.0f}s]", flush=True)
