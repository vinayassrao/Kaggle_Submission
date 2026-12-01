"""E1 (late submission) - zero-fraud zones: in-sample vs in-fold.

Rebuilds v55 exactly (same 225-member pool: 208 public + 16 BASE51 + v54_tabm_fp; LogReg C=0.01,
newton-cholesky, rank-logit inputs) and scores four zone variants on the stacker OOF:
  z14 : Z1-Z4 with the public thresholds (what v55 submitted; thresholds came from the full train set)
  a   : no zones
  b   : only merchant_risk_score < 12.8 (2nd place's narrow zone)
  c   : Z1-Z4 shapes with thresholds re-derived inside each training fold, applied to its validation fold
Splits: S42 (primary) and S7 (second), plus seeds 43/44/45 to reproduce v55's 0.952754.
Gate (late_gate.py): (b) and (c) vs (a). Zones have no copy control, so control gain = 0.
Writes submissions/e1a_v55_nozones.csv and submissions/e1b_v55_mrs128.csv.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression

from common import FLAGS, HERE, OOF_DIR, SUB_DIR, load
from gate import zones as public_zones
from late_gate import SEED_MAIN, SEED_SECOND, auc, compare, fold_ids, gate, r01_by_fold
from v52_wide_fp import BASE51, load_local_member

OUT = os.path.join(HERE, "analysis", "late")
os.makedirs(OUT, exist_ok=True)
C = 0.01


def f8_of(df):
    return (df[FLAGS].sum(1).to_numpy() + (df["cvv_retry_count"].to_numpy() > 0)
            + (df["prior_disputes"].to_numpy() > 0)).astype(int)


def v55_pool(y):
    z = np.load(os.path.join(HERE, "pub_banks", "cached_wide_pool.npz"))
    names = list(z["names"])
    Zo, Zt = [z["Z_oof"].astype(np.float64)], [z["Z_test"].astype(np.float64)]
    for m in list(BASE51) + ["v54_tabm_fp"]:
        a, b = load_local_member(m, y)
        names.append(f"our_{m}")
        Zo.append(a[:, None]); Zt.append(b[:, None])
    return names, np.hstack(Zo), np.hstack(Zt)


def derive_zones(mrs, vel, f8, y):
    """Widest zero-fraud versions of the Z1-Z4 shapes on (mrs, vel, f8, y).
    Z1: mrs < t1.  Z2: vel <= a & mrs < b (all rows).  Z3+Z4: a two-step staircase on f8 == 0 rows.
    A box's mrs bound is the smallest fraud mrs inside its vel range (strict <), so it holds 0 frauds;
    vel thresholds are chosen to cover the most rows not already zoned."""
    t1 = mrs[y == 1].min()
    vv = np.unique(vel)
    mm = np.unique(mrs)

    def min_fraud_mrs(mask):
        # m(a) = min fraud mrs among fraud rows with vel <= a, for every a in vv
        fv, fm = vel[mask & (y == 1)], mrs[mask & (y == 1)]
        o = np.argsort(fv)
        cm = np.minimum.accumulate(fm[o])
        idx = np.searchsorted(fv[o], vv, side="right") - 1
        return np.where(idx >= 0, cm[np.maximum(idx, 0)], np.inf)

    def cum_grid(mask):
        # G[i, j] = rows in mask with vel <= vv[i] and mrs < mm[j]  (j indexes mrs bound mm[j])
        vi = np.searchsorted(vv, vel[mask]); mi = np.searchsorted(mm, mrs[mask])
        H = np.zeros((len(vv), len(mm) + 1))
        np.add.at(H, (vi, mi + 1), 1)
        return H.cumsum(0).cumsum(1)

    def bound_idx(b):
        return np.searchsorted(mm, b, side="left")  # number of mm values < b -> column in cum grid

    z1 = mrs < t1
    # Z2
    m_all = min_fraud_mrs(np.ones(len(y), bool))
    G = cum_grid(~z1)
    cnt2 = G[np.arange(len(vv)), bound_idx(m_all)]
    i2 = int(np.argmax(cnt2)); a2, b2 = vv[i2], m_all[i2]
    z2 = (vel <= a2) & (mrs < b2)
    # Z3/Z4 staircase on f8 == 0
    base = (f8 == 0) & ~z1 & ~z2
    m0 = min_fraud_mrs(f8 == 0)
    G0 = cum_grid(base)
    bi = bound_idx(m0)
    full = G0[np.arange(len(vv)), bi]            # box vel <= a, mrs < m0(a)
    # union of box(a1) and box(a2), a1 < a2: full[a1] + (G0[a2, b(a2)] - G0[a1, b(a2)])
    A1, A2 = np.triu_indices(len(vv), 1)
    U = full[A1] + G0[A2, bi[A2]] - G0[A1, bi[A2]]
    k = int(np.argmax(U))
    a3, b3, a4, b4 = vv[A1[k]], m0[A1[k]], vv[A2[k]], m0[A2[k]]
    return dict(t1=float(t1), a2=float(a2), b2=float(b2), a3=float(a3), b3=float(b3), a4=float(a4), b4=float(b4))


def apply_zones(th, mrs, vel, f8):
    return ((mrs < th["t1"]) | ((vel <= th["a2"]) & (mrs < th["b2"]))
            | ((f8 == 0) & (vel <= th["a3"]) & (mrs < th["b3"])) | ((f8 == 0) & (vel <= th["a4"]) & (mrs < th["b4"])))


def stack_oof(Z, y, folds):
    o = np.zeros(len(y))
    for k in range(5):
        tr, va = folds != k, folds == k
        o[va] = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(Z[tr], y[tr]).decision_function(Z[va])
    return r01_by_fold(o, folds)


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    names, Z, T = v55_pool(y)
    print(f"pool {Z.shape[1]} members [{time.time() - t0:.0f}s]", flush=True)
    mrs, vel, f8 = train["merchant_risk_score"].to_numpy(), train["velocity_score"].to_numpy(), f8_of(train)
    z14 = public_zones(train, FLAGS)

    th_full = derive_zones(mrs, vel, f8, y)
    zfull = apply_zones(th_full, mrs, vel, f8)
    print(f"full-train derived thresholds {th_full}: {zfull.sum()} rows, {y[zfull].sum()} frauds "
          f"(public Z1-4: {z14.sum()} rows)", flush=True)

    res, oofs = {}, {}
    for seed in (SEED_MAIN, SEED_SECOND, 43, 44, 45):
        folds = fold_ids(y, seed)
        p = os.path.join(OUT, f"v55_stack_oof_s{seed}.npy")
        if os.path.exists(p):
            o = np.load(p)
        else:
            o = stack_oof(Z, y, folds)
            np.save(p, o)
        # (c): thresholds from each training fold, applied to its validation fold
        zc = np.zeros(len(y), bool); ths = []
        for k in range(5):
            tr, va = folds != k, folds == k
            th = derive_zones(mrs[tr], vel[tr], f8[tr], y[tr]); ths.append(th)
            zc[va] = apply_zones(th, mrs[va], vel[va], f8[va])
        var = {"a": o, "b": o - 10.0 * (mrs < 12.8), "c": o - 10.0 * zc, "z14": o - 10.0 * z14}
        oofs[seed] = (folds, var)
        res[seed] = {k: auc(v, y) for k, v in var.items()}
        print(f"seed {seed}: " + "  ".join(f"{k} {v:.6f}" for k, v in res[seed].items())
              + f" | (c) zone rows {zc.sum()}, val frauds in zone {y[zc].sum()} [{time.time() - t0:.0f}s]", flush=True)
        if seed == SEED_MAIN:
            for th in ths:
                print("   fold thresholds", {k: round(v, 2) for k, v in th.items()}, flush=True)

    print(f"\nv55 reference (seeds 43/44/45, z14): {np.mean([res[s]['z14'] for s in (43, 44, 45)]):.6f} "
          f"(v55 log: 0.952754)", flush=True)
    summary = {}
    for v in ("b", "c", "z14"):
        f42, s42 = oofs[SEED_MAIN]; f7, s7 = oofs[SEED_SECOND]
        m = compare(s42[v], s42["a"], y, f42)
        s = compare(s7[v], s7["a"], y, f7, boot=False)
        ok, txt = gate(m, s)
        summary[v] = dict(main=m, second=s, passed=ok)
        print(f"gate {v:4s} vs a(no zones): {txt}  fold gains S42 {[f'{g:+.6f}' for g in m['fold_gains']]}", flush=True)
    with open(os.path.join(OUT, "e1_summary.json"), "w") as f:
        json.dump(dict(cv={str(k): v for k, v in res.items()}, gate=summary, th_full=th_full), f, indent=1)

    # test: v55 full refit, three zone variants
    lr = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(Z, y)
    raw = (rankdata(lr.decision_function(T)) - 1) / (len(T) - 1)
    tm, tv, tf8 = test["merchant_risk_score"].to_numpy(), test["velocity_score"].to_numpy(), f8_of(test)
    zt14 = public_zones(test, FLAGS)
    v55 = pd.read_csv(os.path.join(SUB_DIR, "v55_wide_fp_stack.csv"))
    rebuilt = rankdata(raw - 10.0 * zt14) / len(raw)
    print(f"rebuild check: Spearman(rebuilt z14, submitted v55) = {spearmanr(rebuilt, v55['is_fraud']).statistic:.7f}", flush=True)
    for tag, adj in (("e1a_v55_nozones", raw), ("e1b_v55_mrs128", raw - 10.0 * (tm < 12.8))):
        sub = pd.DataFrame({"id": test["id"].values, "is_fraud": rankdata(adj) / len(adj)})
        assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0
        sub.to_csv(os.path.join(SUB_DIR, f"{tag}.csv"), index=False)
        print(f"wrote {tag}.csv", flush=True)
    print(f"done [{time.time() - t0:.0f}s]", flush=True)
