"""v55 - 15-fold nested CV stacker over all 225 cross-author + self-built FP models (incl. v54_tabm_fp if present).
Tests lr_C in (0.003, 0.005, 0.008, 0.01) + non-negative L2 (nn_logreg) + Z1-4 out-of-fold check.
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import FLAGS, HERE, OOF_DIR, SUB_DIR, load, log_result
from fe_keys import rank_logit, safe_logit
from v52_wide_fp import BASE51, load_local_member


def nn_logreg(Z, yy, lam):
    M = Z.shape[1]

    def f(w):
        s = Z @ w[:M] + w[M]
        loss = np.mean(np.logaddexp(0, s) - yy * s) + lam * np.sum(w[:M] ** 2)
        p = expit(s)
        g = np.r_[Z.T @ (p - yy) / len(yy) + 2 * lam * w[:M], np.mean(p - yy)]
        return loss, g

    w0 = np.r_[np.full(M, 1.0 / M), -4.0]
    return minimize(
        f, w0, jac=True, method="L-BFGS-B",
        bounds=[(0, None)] * M + [(None, None)],
        options={"maxiter": 120, "ftol": 1e-8},
    ).x


if __name__ == "__main__":
    train, test, y = load()
    n, n_te = len(y), len(test)
    r01 = lambda v: (rankdata(v) - 1) / (len(v) - 1)

    z = np.load(os.path.join(HERE, "pub_banks", "cached_wide_pool.npz"))
    pub_names = list(z["names"])
    Z_pub_oof = z["Z_oof"].astype(np.float64)
    Z_pub_te = z["Z_test"].astype(np.float64)

    ours_names, ours_oof, ours_te = [], [], []
    candidates = list(BASE51)
    if os.path.exists(os.path.join(OOF_DIR, "v54_tabm_fp_oof.npy")):
        candidates.append("v54_tabm_fp")
    for m in candidates:
        zo, zt = load_local_member(m, y)
        ours_names.append(f"our_{m}")
        ours_oof.append(zo)
        ours_te.append(zt)

    names = pub_names + ours_names
    Z = np.hstack([Z_pub_oof, np.column_stack(ours_oof)])
    T = np.hstack([Z_pub_te, np.column_stack(ours_te)])
    print(f"Pool: pub={len(pub_names)} + ours={len(ours_names)} = {len(names)} total", flush=True)

    SPLITS = [list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(n), y)) for s in (43, 44, 45)]
    mrs, vel = train["merchant_risk_score"].to_numpy(), train["velocity_score"].to_numpy()
    f8 = train[FLAGS].sum(1).to_numpy() + (train["cvv_retry_count"].to_numpy() > 0).astype(int) + (train["prior_disputes"].to_numpy() > 0).astype(int)
    tm, tv = test["merchant_risk_score"].to_numpy(), test["velocity_score"].to_numpy()
    tf8 = test[FLAGS].sum(1).to_numpy() + (test["cvv_retry_count"].to_numpy() > 0).astype(int) + (test["prior_disputes"].to_numpy() > 0).astype(int)
    z14 = (mrs < 13.1) | ((vel <= 4.1) & (mrs <= 20.0)) | ((f8 == 0) & (vel <= 4.1) & (mrs <= 33.8)) | ((f8 == 0) & (vel <= 6.0) & (mrs <= 25.0))
    zt14 = (tm < 13.1) | ((tv <= 4.1) & (tm <= 20.0)) | ((tf8 == 0) & (tv <= 4.1) & (tm <= 33.8)) | ((tf8 == 0) & (tv <= 6.0) & (tm <= 25.0))

    # Gate check: w/ vs w/o v54_tabm_fp if present (at lr_C0.005)
    if "our_v54_tabm_fp" in names:
        print(f"our_v54_tabm_fp OOF AUC={roc_auc_score(y, Z[:, -1]):.5f} | Sp_z14_target={spearmanr(Z[:, -1], Z[:, names.index('our_v50_realmlp_fp')]).statistic:.5f}", flush=True)
        for lbl, cols in [("without_v54", slice(None, -1)), ("with_v54", slice(None))]:
            sc = []
            for sp in SPLITS:
                o = np.zeros(n)
                for tr_i, va_i in sp:
                    o[va_i] = r01(LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=200).fit(Z[tr_i, cols], y[tr_i]).decision_function(Z[va_i, cols]))
                sc.append(roc_auc_score(y, o))
            print(f"  gate {lbl:12s}: mean={np.mean(sc):.6f} {[round(x,6) for x in sc]}", flush=True)

    # Full 15-fold nested CV grid on Z
    res_bare, res_z14, raw_bare = {}, {}, {}
    Cs = (0.003, 0.005, 0.01)
    lams = (1e-4,)
    for C in Cs:
        k = f"lr_C{C}"
        res_bare[k], res_z14[k], raw_bare[k] = [], [], []
    for lam in lams:
        k = f"nnlr_l{lam:g}"
        res_bare[k], res_z14[k], raw_bare[k] = [], [], []

    for si, sp in enumerate(SPLITS):
        pred = {k: np.zeros(n) for k in (f"lr_C{C}" for C in Cs)}
        if si == 0:
            for lam in lams:
                pred[f"nnlr_l{lam:g}"] = np.zeros(n)
        for tr_i, va_i in sp:
            for C in Cs:
                k = f"lr_C{C}"
                pred[k][va_i] = r01(LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(Z[tr_i], y[tr_i]).decision_function(Z[va_i]))
            if si == 0:
                for lam in lams:
                    k = f"nnlr_l{lam:g}"
                    w = nn_logreg(Z[tr_i], y[tr_i], lam)
                    pred[k][va_i] = r01(Z[va_i] @ w[:-1] + w[-1])
        for k, o in pred.items():
            b_sc = roc_auc_score(y, o)
            adj = o.copy(); adj[z14] -= 10.0
            z_sc = roc_auc_score(y, adj)
            res_bare[k].append(b_sc)
            res_z14[k].append(z_sc)
            raw_bare[k].append(b_sc)

    mean_bare = {k: float(np.mean(v)) for k, v in res_bare.items()}
    mean_z14 = {k: float(np.mean(v)) for k, v in res_z14.items()}
    print("\n15-fold (lr) / 5-fold Split0 (nnlr) nested CV results (225m pool):", flush=True)
    for k in mean_bare:
        print(f"  {k:12s} bare={mean_bare[k]:.6f} {[round(x,6) for x in raw_bare[k]]} | +Z1-4={mean_z14[k]:.6f}", flush=True)

    best_k = max(mean_z14, key=mean_z14.get)
    nn_k = max((k for k in mean_z14 if k.startswith("nnlr")), key=mean_z14.get)
    print(f"BEST: {best_k} (+Z1-4={mean_z14[best_k]:.6f}) | NN-BEST: {nn_k} (+Z1-4={mean_z14[nn_k]:.6f})", flush=True)

    if best_k.startswith("lr_C"):
        C_best = float(best_k.split("_C")[1])
        lr_full = LogisticRegression(C=C_best, solver="newton-cholesky", max_iter=200).fit(Z, y)
        raw_t = lr_full.decision_function(T)
        if "our_v54_tabm_fp" in names:
            print("  our_v54_tabm_fp coef:", f"{lr_full.coef_[0][-1]:+.4f}", flush=True)
    else:
        lam_best = float(best_k.split("_l")[1])
        w_full = nn_logreg(Z, y, lam_best)
        raw_t = T @ w_full[:-1] + w_full[-1]
        if "our_v54_tabm_fp" in names:
            print("  our_v54_tabm_fp nn weight:", f"{w_full[-2]:+.4f}", flush=True)

    adj_t = r01(raw_t)
    adj_t[zt14] -= 10.0
    sub_p = rankdata(adj_t, method="average") / len(adj_t)
    sub = pd.DataFrame({"id": test["id"].values, "is_fraud": sub_p})
    assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0 and (sub["id"].values == test["id"].values).all()

    p_sub = os.path.join(SUB_DIR, "v55_wide_fp_stack.csv")
    sub.to_csv(p_sub, index=False)

    # Also save conservative non-negative stack
    lam_nn = float(nn_k.split("_l")[1])
    w_nn = nn_logreg(Z, y, lam_nn)
    adj_nn = r01(T @ w_nn[:-1] + w_nn[-1])
    adj_nn[zt14] -= 10.0
    sub_nn_p = rankdata(adj_nn, method="average") / len(adj_nn)
    sub_nn = pd.DataFrame({"id": test["id"].values, "is_fraud": sub_nn_p})
    assert sub_nn.shape == (299984, 2) and sub_nn.isna().sum().sum() == 0
    sub_nn.to_csv(os.path.join(SUB_DIR, "v55_wide_fp_conservative.csv"), index=False)

    # Stage best to uploads/ cleanly
    uploads = r"C:\Users\vinay\.gemini\antigravity\brain\86bbe9ae-c916-4a75-9709-1812989519dc\browser_sandbox\uploads"
    if os.path.exists(uploads):
        sub.to_csv(os.path.join(uploads, "v55_wide_fp_stack.csv"), index=False)
        sub_nn.to_csv(os.path.join(uploads, "v55_wide_fp_conservative.csv"), index=False)

    # Check Spearman vs submission_best_z14.csv
    z14_df = pd.read_csv(os.path.join(HERE, "fork_v1_out", "submission_best_z14.csv"))
    print(f"Spearman(v55_wide_fp_stack, best_z14) = {spearmanr(sub_p, z14_df['is_fraud'].values).statistic:.6f}", flush=True)
    log_result("v55_wide_fp_stack", mean_z14[best_k], 0.0, 0, f"{len(names)}m ({best_k} bare {mean_bare[best_k]:.6f}) + Z1-4; nn {mean_z14[nn_k]:.6f}")
    print("Saved v55_wide_fp_stack.csv & v55_wide_fp_conservative.csv", flush=True)
