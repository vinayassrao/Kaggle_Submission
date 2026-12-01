"""E4 step 2 - add the 24 GBDT group-average columns to the E2 provenance-clean stack, under the gate.

Baseline : E2 pool (69 members), LogReg C-bag (exact), + mrs < 12.8   (same code as e2_stack.py)
Candidate: E2 pool + 24 E4 group columns, same stacker and zone.
Control  : E2 pool + 24 near-copies of its 24 strongest members (rank-logit + N(0, 0.1) noise,
           re-ranked; correlation ~0.998), same stacker. It adds as many columns as the candidate,
           so the candidate must beat what extra degrees of freedom alone buy.
Gate (late_gate.py): candidate vs baseline with control_gain = control - baseline, on S42 (with bootstrap)
and S7. Information only (not gated): the plain-only and glm-only halves of the bank.
Submits nothing; writes submissions/e4_bank_stack.csv for the caller to submit if the gate passes.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import HERE, SUB_DIR, load
from e2_stack import CS, clean_pool, fit_lr, stack_oofs
from fe_keys import rank_logit
from late_gate import SEED_MAIN, SEED_SECOND, auc, compare, fold_ids, gate

OUT = os.path.join(HERE, "analysis", "late")


def run(Z, y, folds, zb):
    P, worst = stack_oofs(Z, y, folds)
    return P["cbag"] - 10.0 * zb, worst


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    names, Z, T = clean_pool(y)
    g = np.load(os.path.join(OUT, "e4", "groups.npz"))
    gn, G, GT = list(g["names"]), g["Z_oof"].astype(np.float64), g["Z_test"].astype(np.float64)
    zb = train["merchant_risk_score"].to_numpy() < 12.8
    single = np.array([auc(Z[:, j], y) for j in range(Z.shape[1])])
    top = np.argsort(-single)[:G.shape[1]]
    rng = np.random.default_rng(0)
    COPY = np.column_stack([rank_logit(Z[:, j] + rng.normal(0, 0.1, len(y))) for j in top])
    print(f"copy corr min {min(np.corrcoef(Z[:, j], COPY[:, i])[0, 1] for i, j in enumerate(top)):.4f}", flush=True)
    plain = [i for i, s in enumerate(gn) if s.endswith("plain")]
    glmi = [i for i, s in enumerate(gn) if s.endswith("glm")]

    variants = {"cand": np.hstack([Z, G]), "control": np.hstack([Z, COPY]),
                "plain_only": np.hstack([Z, G[:, plain]]), "glm_only": np.hstack([Z, G[:, glmi]])}
    res = {}
    for seed in (SEED_MAIN, SEED_SECOND):
        folds = fold_ids(y, seed)
        base = np.load(os.path.join(OUT, f"e2_oof_s{seed}.npy"))
        r = {"base": base}
        for v, X in variants.items():
            r[v], worst = run(X, y, folds, zb)
            print(f"seed {seed} {v}: {auc(r[v], y):.6f} (max |grad| {worst:.1e}) [{time.time() - t0:.0f}s]", flush=True)
        res[seed] = (folds, r)
        np.save(os.path.join(OUT, f"e4_oof_s{seed}.npy"), r["cand"])

    (f42, r42), (f7, r7) = res[SEED_MAIN], res[SEED_SECOND]
    ctl42 = auc(r42["control"], y) - auc(r42["base"], y)
    ctl7 = auc(r7["control"], y) - auc(r7["base"], y)
    ok, txt = gate(compare(r42["cand"], r42["base"], y, f42, control_gain=ctl42),
                   compare(r7["cand"], r7["base"], y, f7, control_gain=ctl7, boot=False))
    print(f"gate E2 + 24 E4 groups vs E2: {txt}", flush=True)
    info = {v: [auc(res[s][1][v], y) for s in (SEED_MAIN, SEED_SECOND)] for v in ("base", "cand", "control", "plain_only", "glm_only")}
    print("summary (S42, S7):", {k: [round(x, 6) for x in v] for k, v in info.items()}, flush=True)

    # test file (written always; submitted only if the gate passes)
    X, XT = np.hstack([Z, G]), np.hstack([T, GT])
    preds = [(rankdata(fit_lr(X, y, C)[0].decision_function(XT)) - 1) / (len(XT) - 1) for C in CS]
    t = np.mean(preds, 0) - 10.0 * (test["merchant_risk_score"].to_numpy() < 12.8)
    sub = pd.DataFrame({"id": test["id"].values, "is_fraud": rankdata(t) / len(t)})
    assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0
    sub.to_csv(os.path.join(SUB_DIR, "e4_bank_stack.csv"), index=False)
    with open(os.path.join(OUT, "e4_summary.json"), "w") as f:
        json.dump(dict(groups=gn, group_auc={s: auc(G[:, i], y) for i, s in enumerate(gn)}, cv=info,
                       control_gain=[ctl42, ctl7], gate=txt, passed=bool(ok)), f, indent=1)
    print(f"wrote e4_bank_stack.csv; gate {'PASS' if ok else 'FAIL'} [{time.time() - t0:.0f}s]", flush=True)
