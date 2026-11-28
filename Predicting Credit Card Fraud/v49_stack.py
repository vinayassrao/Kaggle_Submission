"""v49 - Master 15-fold nested stacker evaluating v48_xgb_lg4_note_pl10_gpu + swaps over v47 pool."""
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

BASE47 = [
    "v17_glm_lgb10", "v17b_glm_lgb10_s100", "v28_glm_xgb10_gpu", "v19_sparse_glm_10f", "v16_glm_lgb",
    "v26_realmlp", "v27_digit_cnn", "v11_ebm", "v22_lgb4_raw", "v10_spline_logreg", "v28_glm_only",
    "v25_gpt2", "v34_glm_lgb10_tree73", "v39_pl10_lgb_tree73", "v38_pl10_xgb_gpu", "v46_ftt_plr",
]
CANDS = ["v48_xgb_lg4_note_pl10_gpu", "v42_digit_attn", "v40_r2_pl10_xgb_gpu", "v41_r2_pl10_lgb_tree73"]
SWAPS = [
    ("v22_lgb4_raw", "v48_xgb_lg4_note_pl10_gpu"),
    ("v27_digit_cnn", "v42_digit_attn"),
    ("v38_pl10_xgb_gpu", "v40_r2_pl10_xgb_gpu"),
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
    ex = lambda m: os.path.exists(os.path.join(OOF_DIR, f"{m}_oof.npy"))
    cands = [c for c in CANDS if ex(c)]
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

    MEM = {m: load_member(m) for m in BASE47 + cands}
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

    if "v48_xgb_lg4_note_pl10_gpu" in MEM:
        m = "v48_xgb_lg4_note_pl10_gpu"
        print(
            f"  {m}: OOF AUC {roc_auc_score(y, MEM[m][0]):.5f} | "
            f"Sp_v39 {spearmanr(MEM[m][0], MEM['v39_pl10_lgb_tree73'][0]).statistic:.5f} | "
            f"Sp_v22 {spearmanr(MEM[m][0], MEM['v22_lgb4_raw'][0]).statistic:.5f}",
            flush=True,
        )

    REF = "lr_C0.5"
    pool = list(BASE47)
    base_sc, base_f, _ = nested(pool, only=REF)
    print(f"BASE47 ({REF}): {base_sc[REF]:.6f}", flush=True)

    # 1. Additive test for v48
    if "v48_xgb_lg4_note_pl10_gpu" in cands:
        cand_sc, cand_f, _ = nested(pool + ["v48_xgb_lg4_note_pl10_gpu"], only=REF)
        gain = cand_sc[REF] - base_sc[REF]
        up = int((cand_f[REF] > base_f[REF]).sum())
        ok = gain >= 1e-5 and up >= 11
        print(f"  + v48_xgb_lg4_note_pl10_gpu: nested {cand_sc[REF]:.6f}  gain {gain:+.6f}  up {up}/15 -> {'KEEP' if ok else 'drop'}", flush=True)
        if ok:
            pool.append("v48_xgb_lg4_note_pl10_gpu")

    # 2. Family replacement swaps (including v22->v48 individually)
    for old_m, new_m in SWAPS:
        if old_m in pool and new_m in cands and new_m not in pool:
            cur_sc, cur_f, _ = nested(pool, only=REF)
            sw_pool = [new_m if x == old_m else x for x in pool]
            cand_sc, cand_f, _ = nested(sw_pool, only=REF)
            gain = cand_sc[REF] - cur_sc[REF]
            up = int((cand_f[REF] > cur_f[REF]).sum())
            ok = gain >= 5e-6 and up >= 10
            print(f"  swap {old_m} -> {new_m}: nested {cand_sc[REF]:.6f} gain {gain:+.6f} up {up}/15 -> {'SWAP' if ok else 'keep old'}", flush=True)
            if ok:
                pool = sw_pool

    # 3. Joint v27->v42 + v38->v40 check over current pool
    if "v27_digit_cnn" in pool and "v38_pl10_xgb_gpu" in pool and all(ex(x) for x in ("v42_digit_attn", "v40_r2_pl10_xgb_gpu")):
        cur_sc, cur_f, _ = nested(pool, only=REF)
        jpool = ["v42_digit_attn" if x == "v27_digit_cnn" else ("v40_r2_pl10_xgb_gpu" if x == "v38_pl10_xgb_gpu" else x) for x in pool]
        jsc, jf, _ = nested(jpool, only=REF)
        gain = jsc[REF] - cur_sc[REF]
        up = int((jf[REF] > cur_f[REF]).sum())
        ok = gain >= 1e-5 and up >= 8
        print(f"  joint swap (v27->v42, v38->v40): nested {jsc[REF]:.6f} gain {gain:+.6f} up {up}/15 -> {'SWAP' if ok else 'keep old'}", flush=True)
        if ok:
            pool = jpool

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

    oofs = np.zeros(n)
    for tr, va in SPLITS[0]:
        oofs[va] = r01(combiners(Z[tr], y[tr], Z[va])[chosen])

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
    print(f"Z1-Z3 safe check: 15f mean={np.mean(gains_z3):+.7f} min={np.min(gains_z3):+.7f} frauds={sum(fr_z3)} -> {'APPLY Z1-Z3' if use_z3 else 'fallback 2-zone'}", flush=True)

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
    pd.DataFrame({"id": ids, TARGET: main}).to_csv(os.path.join(SUB_DIR, "v49_stack.csv"), index=False)
    np.save(os.path.join(OOF_DIR, "v49_stack_oof.npy"), oofs)
    np.save(os.path.join(OOF_DIR, "v49_stack_test.npy"), main)

    Tc = np.column_stack([load_member(m, prefer_full=False)[1] for m in pool])
    cons = finish(Tc @ w[:-1] + w[-1])
    pd.DataFrame({"id": ids, TARGET: cons}).to_csv(os.path.join(SUB_DIR, "v49_conservative.csv"), index=False)
    print(f"Spearman(main, conservative): {pd.Series(main).corr(pd.Series(cons), method='spearman'):.5f}", flush=True)
    log_result(
        "v49_stack", final_scores[chosen], float(np.std(raw[chosen])), 0,
        f"{chosen} on {len(pool)} members; {'Z1-Z3' if use_z3 else 'Z1-Z2'}",
    )
    print(f"v49_stack: {chosen} nested {final_scores[chosen]:.6f} (with zones avg +{np.mean(gains_z3):.6f})", flush=True)
