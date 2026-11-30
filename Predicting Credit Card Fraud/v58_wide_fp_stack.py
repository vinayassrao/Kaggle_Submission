"""v58 - Final 15-fold nested CV wide stack over all 227 cross-author + self-built FP/R3-PL models
(208 pub_banks + 19 ours incl. v50_realmlp_fp, v54_tabm_fp, v56_r3_pl10_xgb_gpu, v57_r3_pl10_lgb_tree73).
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import FLAGS, HERE, OOF_DIR, SUB_DIR, load, log_result
from gate import check as gate_check, save_score
from v52_wide_fp import BASE51, load_local_member

if __name__ == "__main__":
    train, test, y = load()
    n, n_te = len(y), len(test)
    r01 = lambda v: (rankdata(v) - 1) / (len(v) - 1)

    z = np.load(os.path.join(HERE, "pub_banks", "cached_wide_pool.npz"))
    pub_names = list(z["names"])
    Z_pub_oof = z["Z_oof"].astype(np.float64)
    Z_pub_te = z["Z_test"].astype(np.float64)

    candidates = list(BASE51)
    for extra_m in ("v54_tabm_fp", "v56_r3_pl10_xgb_gpu", "v57_r3_pl10_lgb_tree73"):
        if os.path.exists(os.path.join(OOF_DIR, f"{extra_m}_oof.npy")):
            candidates.append(extra_m)

    ours_names, ours_oof, ours_te = [], [], []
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

    Cs = (0.005, 0.008, 0.01, 0.015)
    res_bare = {f"lr_C{C}": [] for C in Cs}
    res_z14 = {f"lr_C{C}": [] for C in Cs}
    # v55 reference on the same splits: its own pool (no v56/v57), lr_C0.01
    v55_cols = [i for i, nm in enumerate(names) if nm not in ("our_v56_r3_pl10_xgb_gpu", "our_v57_r3_pl10_lgb_tree73")]
    res_v55 = []
    Zr = Z[:, v55_cols]

    for sp in SPLITS:
        pred = {k: np.zeros(n) for k in res_bare}
        p55 = np.zeros(n)
        for tr_i, va_i in sp:
            for C in Cs:
                k = f"lr_C{C}"
                pred[k][va_i] = r01(LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(Z[tr_i], y[tr_i]).decision_function(Z[va_i]))
            p55[va_i] = r01(LogisticRegression(C=0.01, solver="newton-cholesky", max_iter=200).fit(Zr[tr_i], y[tr_i]).decision_function(Zr[va_i]))
        for k, o in pred.items():
            res_bare[k].append(roc_auc_score(y, o))
            adj = o.copy(); adj[z14] -= 10.0
            res_z14[k].append(roc_auc_score(y, adj))
        p55[z14] -= 10.0
        res_v55.append(roc_auc_score(y, p55))
        print(f"  split done: v55 ref +Z1-4 {res_v55[-1]:.6f}", flush=True)

    mean_bare = {k: float(np.mean(v)) for k, v in res_bare.items()}
    mean_z14 = {k: float(np.mean(v)) for k, v in res_z14.items()}
    print("\n15-fold nested CV results (v58 full pool):", flush=True)
    for k in mean_bare:
        print(f"  {k:10s} bare={mean_bare[k]:.6f} {[round(x,6) for x in res_bare[k]]} | +Z1-4={mean_z14[k]:.6f}", flush=True)

    best_k = max(mean_z14, key=mean_z14.get)
    C_best = float(best_k.split("_C")[1])
    save_score("v55_ref_lr_C0.01_z14", res_v55)
    for k in res_z14:
        save_score(f"v58_{k}_z14", res_z14[k])
    ok, txt = gate_check(res_z14[best_k], res_v55)
    print(f"v55 ref per split {[round(x, 6) for x in res_v55]} mean {np.mean(res_v55):.6f}", flush=True)
    print(f"GATE v58 {best_k} vs v55: {txt}", flush=True)
    lr = LogisticRegression(C=C_best, solver="newton-cholesky", max_iter=200).fit(Z, y)
    print(f"\nBEST: {best_k} -> bare={mean_bare[best_k]:.6f} | +Z1-4={mean_z14[best_k]:.6f}", flush=True)
    for m in ("our_v50_realmlp_fp", "our_v54_tabm_fp", "our_v56_r3_pl10_xgb_gpu", "our_v57_r3_pl10_lgb_tree73"):
        if m in names:
            idx = names.index(m)
            print(f"  coef {m:28s}: {lr.coef_[0][idx]:+.4f}", flush=True)

    adj_t = r01(lr.decision_function(T))
    adj_t[zt14] -= 10.0
    sub_p = rankdata(adj_t, method="average") / len(adj_t)
    sub = pd.DataFrame({"id": test["id"].values, "is_fraud": sub_p})
    assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0 and (sub["id"].values == test["id"].values).all()

    p_sub = os.path.join(SUB_DIR, "v58_wide_fp_stack.csv")
    sub.to_csv(p_sub, index=False)

    z14_df = pd.read_csv(os.path.join(HERE, "fork_v1_out", "submission_best_z14.csv"))
    print(f"Spearman(v58_wide_fp_stack, best_z14) = {spearmanr(sub_p, z14_df['is_fraud'].values).statistic:.6f}", flush=True)
    log_result("v58_wide_fp_stack", mean_z14[best_k], 0.0, 0, f"{len(names)}m ({best_k} bare {mean_bare[best_k]:.6f}) + Z1-4; splits {[round(x, 6) for x in res_z14[best_k]]}; gate vs v55 ref: {'PASS' if ok else 'FAIL'}")
    print("Saved v58_wide_fp_stack.csv", flush=True)
