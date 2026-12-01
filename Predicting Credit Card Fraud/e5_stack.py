"""E5 step 2 - add replica-LM column(s) to the E2 provenance-clean stack, under the gate.

Baseline : E2 pool (69 members), LogReg C-bag (exact) + mrs < 12.8.
Candidate: E2 pool + the replica LM column(s) given on the command line (e5_lm/out/<tag>/rep_{train,test}.npy).
Control  : E2 pool + the same number of near-copies of its strongest members (rank-logit + N(0, 0.1)).
The replica never saw a competition label, so its train scores are out-of-sample for every row and fit
any split. Gate: late_gate.py, S42 (bootstrap) + S7. Writes submissions/e5_<tag>_stack.csv.
usage: python e5_stack.py lm [lm_nat ...]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import HERE, SUB_DIR, load
from e2_stack import CS, clean_pool, fit_lr, stack_oofs
from fe_keys import rank_logit
from late_gate import SEED_MAIN, SEED_SECOND, auc, compare, fold_ids, gate

OUT = os.path.join(HERE, "analysis", "late")

if __name__ == "__main__":
    t0 = time.time()
    tags = sys.argv[1:] or ["lm"]
    train, test, y = load()
    names, Z, T = clean_pool(y)
    L = np.column_stack([rank_logit(np.load(os.path.join(HERE, "e5_lm", "out", t, "rep_train.npy"))) for t in tags])
    LT = np.column_stack([rank_logit(np.load(os.path.join(HERE, "e5_lm", "out", t, "rep_test.npy"))) for t in tags])
    for j, t in enumerate(tags):
        r = [np.corrcoef(rankdata(L[:, j]), rankdata(Z[:, i]))[0, 1] for i in range(Z.shape[1])]
        print(f"replica {t}: AUC {auc(L[:, j], y):.5f}, max rank corr with pool {max(r):.4f} "
              f"({names[int(np.argmax(r))]})", flush=True)
    zb = train["merchant_risk_score"].to_numpy() < 12.8
    single = np.array([auc(Z[:, j], y) for j in range(Z.shape[1])])
    top = np.argsort(-single)[:L.shape[1]]
    rng = np.random.default_rng(0)
    COPY = np.column_stack([rank_logit(Z[:, j] + rng.normal(0, 0.1, len(y))) for j in top])

    res = {}
    for seed in (SEED_MAIN, SEED_SECOND):
        folds = fold_ids(y, seed)
        r = {"base": np.load(os.path.join(OUT, f"e2_oof_s{seed}.npy"))}
        for v, X in (("cand", np.hstack([Z, L])), ("control", np.hstack([Z, COPY]))):
            P, worst = stack_oofs(X, y, folds)
            r[v] = P["cbag"] - 10.0 * zb
            print(f"seed {seed} {v}: {auc(r[v], y):.6f} (max |grad| {worst:.1e}) [{time.time() - t0:.0f}s]", flush=True)
        res[seed] = (folds, r)
    (f42, r42), (f7, r7) = res[SEED_MAIN], res[SEED_SECOND]
    c42 = auc(r42["control"], y) - auc(r42["base"], y)
    c7 = auc(r7["control"], y) - auc(r7["base"], y)
    ok, txt = gate(compare(r42["cand"], r42["base"], y, f42, control_gain=c42),
                   compare(r7["cand"], r7["base"], y, f7, control_gain=c7, boot=False))
    print(f"gate E2 + {tags} vs E2: {txt}", flush=True)

    X, XT = np.hstack([Z, L]), np.hstack([T, LT])
    preds = [(rankdata(fit_lr(X, y, C)[0].decision_function(XT)) - 1) / (len(XT) - 1) for C in CS]
    t = np.mean(preds, 0) - 10.0 * (test["merchant_risk_score"].to_numpy() < 12.8)
    sub = pd.DataFrame({"id": test["id"].values, "is_fraud": rankdata(t) / len(t)})
    assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0
    tag = "_".join(tags)
    sub.to_csv(os.path.join(SUB_DIR, f"e5_{tag}_stack.csv"), index=False)
    with open(os.path.join(OUT, f"e5_{tag}_summary.json"), "w") as f:
        json.dump(dict(tags=tags, replica_auc=[auc(L[:, j], y) for j in range(L.shape[1])],
                       cv={k: [auc(res[s][1][k], y) for s in res] for k in ("base", "cand", "control")},
                       control_gain=[c42, c7], gate=txt, passed=bool(ok)), f, indent=1)
    print(f"wrote e5_{tag}_stack.csv; gate {'PASS' if ok else 'FAIL'} [{time.time() - t0:.0f}s]", flush=True)
