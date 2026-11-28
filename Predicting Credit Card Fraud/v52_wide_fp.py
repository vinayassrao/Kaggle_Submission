"""v52 - 15-fold nested CV wide stack combining fork_v1_out (40), our self-built v51 pool (incl. v50_realmlp_fp 20k/1M FP), megayak_lm, and weni_bpe."""
import json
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

BASE51 = [
    "v17_glm_lgb10", "v17b_glm_lgb10_s100", "v28_glm_xgb10_gpu", "v19_sparse_glm_10f", "v16_glm_lgb",
    "v50_realmlp_fp", "v42_digit_attn", "v11_ebm", "v22_lgb4_raw", "v10_spline_logreg", "v28_glm_only",
    "v25_gpt2", "v34_glm_lgb10_tree73", "v39_pl10_lgb_tree73", "v40_r2_pl10_xgb_gpu", "v46_ftt_plr",
]
NATIVE10 = ("lgb10", "xgb10", "_10f", "glm_only", "tree73", "cb10", "pl10")


def to_score(arr):
    """Return raw logits if already unbounded, otherwise clipped safe_logit."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6:
        return arr
    return safe_logit(arr)


def load_local_member(m, y, prefer_full=True):
    o = np.load(os.path.join(OOF_DIR, f"{m}_oof.npy"))
    z = to_score(o)
    k_native = 10 if any(t in m for t in NATIVE10) else 5
    zs = np.zeros_like(z)
    for _, va in StratifiedKFold(k_native, shuffle=True, random_state=42).split(np.zeros(len(y)), y):
        zs[va] = (z[va] - z[va].mean()) / (z[va].std() + 1e-12)
    order = ("_full.npy", "_test.npy") if prefer_full else ("_test.npy", "_full.npy")
    for suf in order:
        p = os.path.join(OOF_DIR, m + suf)
        if os.path.exists(p):
            t = np.load(p)
            return rank_logit(zs), rank_logit(to_score(t))
    raise FileNotFoundError(m)


def combiners(Ztr, ytr, Zev):
    out = {}
    for C in (0.005, 0.01, 0.05, 0.2):
        out[f"lr_C{C}"] = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(Ztr, ytr).decision_function(Zev)
    return out


if __name__ == "__main__":
    train, test, y = load()
    n, n_te = len(y), len(test)
    r01 = lambda v: (rankdata(v) - 1) / (len(v) - 1)

    MEM = {}
    # 1. Self-built v51 pool (16 members)
    ours_names = []
    for m in BASE51:
        MEM[f"our_{m}"] = load_local_member(m, y)
        ours_names.append(f"our_{m}")

    # 2. fork_v1_out self-trained OOF pool (40 members)
    fork_dir = os.path.join(HERE, "fork_v1_out")
    with open(os.path.join(fork_dir, "oof_manifest.json")) as f:
        manifest = json.load(f)
    fork_names = []
    for k in manifest:
        op, tp = os.path.join(fork_dir, f"oof_{k}.npy"), os.path.join(fork_dir, f"test_{k}.npy")
        if os.path.exists(op) and os.path.exists(tp):
            o, t = np.load(op), np.load(tp)
            assert o.shape == (n,) and t.shape == (n_te,) and np.isfinite(o).all() and np.isfinite(t).all()
            MEM[f"fk_{k}"] = (rank_logit(to_score(o)), rank_logit(to_score(t)))
            fork_names.append(f"fk_{k}")

    # 3. CC0 public banks: megayak_lm + weni_bpe (7)
    pub_names = []
    mega_o = np.load(os.path.join(HERE, "pub_banks", "megayak_lm", "lm_oof.npy"))
    mega_t = np.load(os.path.join(HERE, "pub_banks", "megayak_lm", "lm_test.npy"))
    assert mega_o.shape == (n,) and mega_t.shape == (n_te,)
    MEM["pub_megayak_lm"] = (rank_logit(to_score(mega_o)), rank_logit(to_score(mega_t)))
    pub_names.append("pub_megayak_lm")

    weni_dir = os.path.join(HERE, "pub_banks", "weni_bpe")
    for fn in sorted(os.listdir(weni_dir)):
        if fn.startswith("oof_") and fn.endswith(".npy"):
            stem = fn[4:-4]
            o = np.load(os.path.join(weni_dir, fn))
            t = np.load(os.path.join(weni_dir, f"test_{stem}.npy"))
            assert o.shape == (n,) and t.shape == (n_te,) and np.isfinite(o).all() and np.isfinite(t).all()
            MEM[f"pub_{stem}"] = (rank_logit(to_score(o)), rank_logit(to_score(t)))
            pub_names.append(f"pub_{stem}")

    print(f"Pool counts -> ours:{len(ours_names)} fork:{len(fork_names)} pub:{len(pub_names)} total:{len(MEM)}", flush=True)
    for m in pub_names + ["our_v50_realmlp_fp", "our_v46_ftt_plr", "our_v42_digit_attn", "our_v40_r2_pl10_xgb_gpu"]:
        print(f"  {m:28s} OOF AUC={roc_auc_score(y, MEM[m][0]):.5f}", flush=True)

    SPLITS = [list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(n), y)) for s in (43, 44, 45)]

    def nested(names):
        Z = np.column_stack([MEM[m][0] for m in names])
        res = {}
        preds = {}
        for si, sp in enumerate(SPLITS):
            pred = {}
            for tr_i, va_i in sp:
                for k, v in combiners(Z[tr_i], y[tr_i], Z[va_i]).items():
                    pred.setdefault(k, np.zeros(n))[va_i] = r01(v)
            for k, v in pred.items():
                res.setdefault(k, []).append(roc_auc_score(y, v))
                if si == 0:
                    preds[k] = v
        return {k: float(np.mean(v)) for k, v in res.items()}, res, preds

    suites = [
        ("ours_only_16", ours_names),
        ("fork_only_40", fork_names),
        ("fork40_plus_ours16", fork_names + ours_names),
        ("full_wide_fp_64_no_v50", [m for m in (fork_names + ours_names + pub_names) if m != "our_v50_realmlp_fp"]),
        ("full_wide_fp_64", fork_names + ours_names + pub_names),
    ]

    best_overall = None
    best_suite = None
    for sname, snames in suites:
        sc, raw, _ = nested(snames)
        bk = max(sc, key=sc.get)
        print(f"\n[{sname}] ({len(snames)}m) best={bk} mean={sc[bk]:.6f} seeds={[round(x,6) for x in raw[bk]]}", flush=True)
        for k, v in sorted(sc.items()):
            print(f"  {k:10s} {v:.6f}", flush=True)
        if sname == "full_wide_fp_64":
            best_overall = (bk, sc[bk], snames)

    # Evaluate Z1-Z3 vs Z1-Z4 on Split 0 OOF of best_overall
    bk, best_cv, full_names = best_overall
    C_val = float(bk.split("_C")[1])
    Z = np.column_stack([MEM[m][0] for m in full_names])
    T = np.column_stack([MEM[m][1] for m in full_names])
    sp0 = SPLITS[0]
    oof_sp0 = np.zeros(n)
    for tr_i, va_i in sp0:
        oof_sp0[va_i] = r01(LogisticRegression(C=C_val, solver="newton-cholesky", max_iter=200).fit(Z[tr_i], y[tr_i]).decision_function(Z[va_i]))
    raw_auc0 = roc_auc_score(y, oof_sp0)

    mrs, vel = train["merchant_risk_score"].to_numpy(), train["velocity_score"].to_numpy()
    f8 = train[FLAGS].sum(1).to_numpy() + (train["cvv_retry_count"].to_numpy() > 0).astype(int) + (train["prior_disputes"].to_numpy() > 0).astype(int)
    tm, tv = test["merchant_risk_score"].to_numpy(), test["velocity_score"].to_numpy()
    tf8 = test[FLAGS].sum(1).to_numpy() + (test["cvv_retry_count"].to_numpy() > 0).astype(int) + (test["prior_disputes"].to_numpy() > 0).astype(int)

    # Hardcoded zero-fraud Z1-Z4 from alexchilton notebook verified on 700k:
    # Z1: mrs < 13.1 | Z2: vel <= 4.1 & mrs <= 20 | Z3: clear & vel <= 4.1 & mrs <= 33.8 | Z4: clear & vel <= 6.0 & mrs <= 25
    z1 = mrs < 13.1
    z2 = (vel <= 4.1) & (mrs <= 20.0)
    z3 = (f8 == 0) & (vel <= 4.1) & (mrs <= 33.8)
    z4 = (f8 == 0) & (vel <= 6.0) & (mrs <= 25.0)
    z13 = z1 | z2 | z3
    z14 = z13 | z4
    print(f"\nSplit0 bare OOF={raw_auc0:.6f} | Z1-3 frauds={int(y[z13].sum())} | Z1-4 frauds={int(y[z14].sum())}", flush=True)
    for zname, zm in [("Z1-3", z13), ("Z1-4", z14)]:
        adj = oof_sp0.copy()
        adj[zm] -= 10.0
        print(f"  {zname}: rows={int(zm.sum())}, OOF={roc_auc_score(y, adj):.6f} ({roc_auc_score(y, adj)-raw_auc0:+.6f})", flush=True)

    lr_full = LogisticRegression(C=C_val, solver="newton-cholesky", max_iter=200).fit(Z, y)
    top_idx = np.argsort(-np.abs(lr_full.coef_[0]))[:15]
    print("\nTop 15 coefs in full_wide_fp_64:", flush=True)
    for idx in top_idx:
        print(f"  {full_names[idx]:28s}: {lr_full.coef_[0][idx]:+.4f}", flush=True)

    raw_test = lr_full.decision_function(T)
    zt14 = (tm < 13.1) | ((tv <= 4.1) & (tm <= 20.0)) | ((tf8 == 0) & (tv <= 4.1) & (tm <= 33.8)) | ((tf8 == 0) & (tv <= 6.0) & (tm <= 25.0))
    # Push Z1-4 cleanly to bottom while ordering within Z1-4 using raw model rank
    adj_test = r01(raw_test)
    adj_test[zt14] -= 10.0
    sub_p = rankdata(adj_test, method="average") / len(adj_test)

    sub = pd.DataFrame({"id": test["id"].values, "is_fraud": sub_p})
    assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0
    assert sub["is_fraud"].min() >= 0.0 and sub["is_fraud"].max() <= 1.0

    p1 = os.path.join(SUB_DIR, "v52_wide_fp.csv")
    p2 = r"C:\Users\vinay\.gemini\antigravity\brain\86bbe9ae-c916-4a75-9709-1812989519dc\browser_sandbox\uploads\v52_wide_fp.csv"
    sub.to_csv(p1, index=False)
    sub.to_csv(p2, index=False)
    log_result("v52_wide_fp", best_cv, 0.0, 0, f"64m ({bk}) + Z1-4 test({int(zt14.sum())})")
    print(f"Saved v52_wide_fp.csv (Z1-4 test={int(zt14.sum())}, range=[{sub_p.min():.6f}, {sub_p.max():.6f}])", flush=True)
