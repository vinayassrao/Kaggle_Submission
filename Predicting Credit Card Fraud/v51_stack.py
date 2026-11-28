"""v51 - 15-fold nested CV stacker evaluating self-built v50_realmlp_fp (replacing v26_realmlp) over v49 pool."""
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import DATA, FLAGS, OOF_DIR, SUB_DIR, TARGET, load, log_result
from fe_keys import rank_logit, safe_logit

BASE49 = [
    "v17_glm_lgb10", "v17b_glm_lgb10_s100", "v28_glm_xgb10_gpu", "v19_sparse_glm_10f", "v16_glm_lgb",
    "v26_realmlp", "v42_digit_attn", "v11_ebm", "v22_lgb4_raw", "v10_spline_logreg", "v28_glm_only",
    "v25_gpt2", "v34_glm_lgb10_tree73", "v39_pl10_lgb_tree73", "v40_r2_pl10_xgb_gpu", "v46_ftt_plr",
]
NATIVE10 = ("lgb10", "xgb10", "_10f", "glm_only", "tree73", "cb10", "pl10")


def native_k(m):
    if m == "v36_pl_lgb5_tree73":
        return 5
    return 10 if any(t in m for t in NATIVE10) else 5


def nn_logreg(Z, yy, lam):
    M = Z.shape[1]

    def f(w):
        s = Z @ w[:M] + w[M]
        loss = np.mean(np.logaddexp(0, s) - yy * s) + lam * np.sum(w[:M] ** 2)
        p = expit(s)
        g = np.r_[Z.T @ (p - yy) / len(yy) + 2 * lam * w[:M], np.mean(p - yy)]
        return loss, g

    w0 = np.r_[np.full(M, 1.0 / M), -4.0]
    return minimize(f, w0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * M + [(None, None)]).x


def combiners(Ztr, ytr, Zev):
    out = {}
    for C in (0.05, 0.1, 0.2, 0.5, 1.0):
        out[f"lr_C{C}"] = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(Ztr, ytr).decision_function(Zev)
    for lam in (1e-4, 1e-5):
        w = nn_logreg(Ztr, ytr, lam)
        out[f"nnlr_l{lam:g}"] = Zev @ w[:-1] + w[-1]
    return out


if __name__ == "__main__":
    train, test, y = load()
    n = len(y)
    r01 = lambda v: (rankdata(v) - 1) / (len(v) - 1)

    def load_member(m, prefer_full=True):
        o = np.load(os.path.join(OOF_DIR, f"{m}_oof.npy"))
        z = safe_logit(o)
        zs = np.zeros_like(z)
        for _, va in StratifiedKFold(native_k(m), shuffle=True, random_state=42).split(np.zeros(n), y):
            zs[va] = (z[va] - z[va].mean()) / (z[va].std() + 1e-12)
        order = ("_full.npy", "_test.npy") if prefer_full else ("_test.npy", "_full.npy")
        for suf in order:
            p = os.path.join(OOF_DIR, m + suf)
            if os.path.exists(p):
                return rank_logit(zs), rank_logit(np.load(p)), suf
        raise FileNotFoundError(m)

    MEM = {m: load_member(m) for m in BASE49 + ["v50_realmlp_fp"]}
    SPLITS = [list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(n), y)) for s in (43, 44, 45)]

    def nested(names, only=None):
        Z = np.column_stack([MEM[m][0] for m in names])
        res, fold_aucs = {}, {}
        for sp in SPLITS:
            pred = {}
            for tr, va in sp:
                for k, v in combiners(Z[tr], y[tr], Z[va]).items():
                    if only and k != only:
                        continue
                    pred.setdefault(k, np.zeros(n))[va] = r01(v)
            for k, v in pred.items():
                res.setdefault(k, []).append(roc_auc_score(y, v))
                fold_aucs.setdefault(k, []).extend(roc_auc_score(y[va], v[va]) for _, va in sp)
        return {k: float(np.mean(v)) for k, v in res.items()}, {k: np.array(v) for k, v in fold_aucs.items()}, res

    print(
        f"v50_realmlp_fp OOF AUC={roc_auc_score(y, MEM['v50_realmlp_fp'][0]):.5f} | "
        f"Sp_v39={spearmanr(MEM['v50_realmlp_fp'][0], MEM['v39_pl10_lgb_tree73'][0]).statistic:.5f} | "
        f"Sp_v26={spearmanr(MEM['v50_realmlp_fp'][0], MEM['v26_realmlp'][0]).statistic:.5f}",
        flush=True,
    )

    REF = "lr_C0.2"
    pool = list(BASE49)
    b_sc, b_f, _ = nested(pool, only=REF)
    a_sc, a_f, _ = nested(pool + ["v50_realmlp_fp"], only=REF)
    s_pool = ["v50_realmlp_fp" if x == "v26_realmlp" else x for x in pool]
    s_sc, s_f, _ = nested(s_pool, only=REF)
    print(f"BASE49 ({REF}): {b_sc[REF]:.6f}", flush=True)
    print(f"  + v50_realmlp_fp          : {a_sc[REF]:.6f} (gain {a_sc[REF]-b_sc[REF]:+.6f}, up {(a_f[REF]>b_f[REF]).sum()}/15)", flush=True)
    print(f"  swap v26 -> v50_realmlp_fp: {s_sc[REF]:.6f} (gain {s_sc[REF]-b_sc[REF]:+.6f}, up {(s_f[REF]>b_f[REF]).sum()}/15)", flush=True)

    if s_sc[REF] >= a_sc[REF] and s_sc[REF] > b_sc[REF]:
        pool = s_pool
    elif a_sc[REF] > b_sc[REF]:
        pool = pool + ["v50_realmlp_fp"]

    final_scores, _, raw = nested(pool)
    print("\nfinal pool:", pool, flush=True)
    for k, v in final_scores.items():
        print(f"  {k:12s} {v:.6f}  {[round(x, 6) for x in raw[k]]}", flush=True)
    best = max(final_scores, key=final_scores.get)
    nn_best = max((k for k in final_scores if k.startswith("nnlr")), key=final_scores.get)
    chosen = nn_best if final_scores[best] - final_scores[nn_best] <= 2e-5 else best
    print(f"best {best} {final_scores[best]:.6f} | best non-neg {nn_best} {final_scores[nn_best]:.6f} -> chosen {chosen}", flush=True)

    Z = np.column_stack([MEM[m][0] for m in pool])
    T = np.column_stack([MEM[m][1] for m in pool])
    full_out = combiners(Z, y, T)
    lam = float(nn_best.split("_l")[1])
    w = nn_logreg(Z, y, lam)

    mrs, vel = train["merchant_risk_score"].to_numpy(), train["velocity_score"].to_numpy()
    f8 = train[FLAGS].sum(1).to_numpy() + (train["cvv_retry_count"].to_numpy() > 0).astype(int) + (train["prior_disputes"].to_numpy() > 0).astype(int)
    tm, tv = test["merchant_risk_score"].to_numpy(), test["velocity_score"].to_numpy()
    tf8 = test[FLAGS].sum(1).to_numpy() + (test["cvv_retry_count"].to_numpy() > 0).astype(int) + (test["prior_disputes"].to_numpy() > 0).astype(int)

    gains_z3, fr_z3 = [], []
    for sp in SPLITS:
        o_sp = np.zeros(n)
        for tr, va in sp:
            o_sp[va] = r01(combiners(Z[tr], y[tr], Z[va])[chosen])
        for tr, va in sp:
            t1 = mrs[tr][y[tr] == 1].min()
            tf8_thr = min(30.0, float(mrs[tr][(f8[tr] == 0) & (vel[tr] <= 4.1) & (y[tr] == 1)].min() - 4.0))
            zm = (mrs[va] < t1) | ((vel[va] <= 4.1) & (mrs[va] <= 20.0)) | ((f8[va] == 0) & (vel[va] <= 4.1) & (mrs[va] < tf8_thr))
            adj = o_sp[va].copy()
            adj[zm] -= 10
            gains_z3.append(roc_auc_score(y[va], adj) - roc_auc_score(y[va], o_sp[va]))
            fr_z3.append(int(y[va][zm].sum()))

    use_z3 = all(g > 0 for g in gains_z3) and sum(fr_z3) == 0
    print(f"Z1-Z3 safe check: 15f mean={np.mean(gains_z3):+.7f} min={np.min(gains_z3):+.7f} frauds={sum(fr_z3)}", flush=True)
    t1_full = mrs[y == 1].min()
    tf8_full = min(30.0, float(mrs[(f8 == 0) & (vel <= 4.1) & (y == 1)].min() - 4.0))
    zt = (tm < t1_full) | ((tv <= 4.1) & (tm <= 20.0))
    if use_z3:
        zt = zt | ((tf8 == 0) & (tv <= 4.1) & (tm < tf8_full))

    def finish(score):
        s = r01(score).copy()
        s[zt] -= 10
        return r01(s)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    main = finish(full_out[chosen])
    pd.DataFrame({"id": ids, TARGET: main}).to_csv(os.path.join(SUB_DIR, "v51_stack.csv"), index=False)
    np.save(os.path.join(OOF_DIR, "v51_stack_test.npy"), main)

    Tc = np.column_stack([load_member(m, prefer_full=False)[1] for m in pool])
    cons = finish(Tc @ w[:-1] + w[-1])
    pd.DataFrame({"id": ids, TARGET: cons}).to_csv(os.path.join(SUB_DIR, "v51_conservative.csv"), index=False)
    log_result(
        "v51_stack", final_scores[chosen], float(np.std(raw[chosen])), 0,
        f"{chosen} on {len(pool)} members (v50_realmlp_fp); {'Z1-Z3' if use_z3 else 'Z1-Z2'}",
    )
    print(f"v51_stack: {chosen} nested {final_scores[chosen]:.6f} (with zones avg +{np.mean(gains_z3):.6f})", flush=True)
