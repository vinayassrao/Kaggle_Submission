"""v53 - Non-PL 62-model wide stack (no PL v39/v40) + v50_realmlp_fp + Z1-4 + 0.60*best_z14 / 0.40*v52 blend."""
import json
import os

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import FLAGS, HERE, SUB_DIR, load, log_result
from fe_keys import rank_logit
from v52_wide_fp import BASE51, load_local_member, to_score

if __name__ == "__main__":
    train, test, y = load()
    n, n_te = len(y), len(test)
    r01 = lambda v: (rankdata(v) - 1) / (len(v) - 1)

    MEM = {}
    for m in BASE51:
        if "pl10" not in m and "pl_" not in m:
            MEM[f"our_{m}"] = load_local_member(m, y)

    fork_dir = os.path.join(HERE, "fork_v1_out")
    with open(os.path.join(fork_dir, "oof_manifest.json")) as f:
        man = json.load(f)
    for k in man:
        op, tp = os.path.join(fork_dir, f"oof_{k}.npy"), os.path.join(fork_dir, f"test_{k}.npy")
        if os.path.exists(op) and os.path.exists(tp):
            MEM[f"fk_{k}"] = (rank_logit(to_score(np.load(op))), rank_logit(to_score(np.load(tp))))

    MEM["pub_megayak_lm"] = (
        rank_logit(to_score(np.load(os.path.join(HERE, "pub_banks", "megayak_lm", "lm_oof.npy")))),
        rank_logit(to_score(np.load(os.path.join(HERE, "pub_banks", "megayak_lm", "lm_test.npy")))),
    )
    weni = os.path.join(HERE, "pub_banks", "weni_bpe")
    for fn in sorted(os.listdir(weni)):
        if fn.startswith("oof_") and fn.endswith(".npy"):
            st = fn[4:-4]
            MEM[f"pub_{st}"] = (
                rank_logit(to_score(np.load(os.path.join(weni, fn)))),
                rank_logit(to_score(np.load(os.path.join(weni, f"test_{st}.npy")))),
            )

    names = sorted(MEM.keys())
    Z = np.column_stack([MEM[m][0] for m in names])
    T = np.column_stack([MEM[m][1] for m in names])

    # 5-fold CV for lr_C0.05 (fast)
    sp0 = list(StratifiedKFold(5, shuffle=True, random_state=43).split(np.zeros(n), y))
    oof = np.zeros(n)
    for tr_i, va_i in sp0:
        oof[va_i] = r01(LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=200).fit(Z[tr_i], y[tr_i]).decision_function(Z[va_i]))
    bare_auc = roc_auc_score(y, oof)

    mrs, vel = train["merchant_risk_score"].to_numpy(), train["velocity_score"].to_numpy()
    f8 = train[FLAGS].sum(1).to_numpy() + (train["cvv_retry_count"].to_numpy() > 0).astype(int) + (train["prior_disputes"].to_numpy() > 0).astype(int)
    tm, tv = test["merchant_risk_score"].to_numpy(), test["velocity_score"].to_numpy()
    tf8 = test[FLAGS].sum(1).to_numpy() + (test["cvv_retry_count"].to_numpy() > 0).astype(int) + (test["prior_disputes"].to_numpy() > 0).astype(int)

    z14 = (mrs < 13.1) | ((vel <= 4.1) & (mrs <= 20.0)) | ((f8 == 0) & (vel <= 4.1) & (mrs <= 33.8)) | ((f8 == 0) & (vel <= 6.0) & (mrs <= 25.0))
    adj_oof = oof.copy()
    adj_oof[z14] -= 10.0
    z14_auc = roc_auc_score(y, adj_oof)
    print(f"v53 no-PL ({len(names)}m) bare OOF={bare_auc:.6f} | +Z1-4 OOF={z14_auc:.6f}", flush=True)

    lr = LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=200).fit(Z, y)
    for idx in np.argsort(-np.abs(lr.coef_[0]))[:10]:
        print(f"  {names[idx]:28s}: {lr.coef_[0][idx]:+.4f}", flush=True)

    adj_test = r01(lr.decision_function(T))
    zt14 = (tm < 13.1) | ((tv <= 4.1) & (tm <= 20.0)) | ((tf8 == 0) & (tv <= 4.1) & (tm <= 33.8)) | ((tf8 == 0) & (tv <= 6.0) & (tm <= 25.0))
    adj_test[zt14] -= 10.0
    sub_p = rankdata(adj_test, method="average") / len(adj_test)
    sub = pd.DataFrame({"id": test["id"].values, "is_fraud": sub_p})
    assert sub.shape == (299984, 2) and sub.isna().sum().sum() == 0

    uploads = r"C:\Users\vinay\.gemini\antigravity\brain\86bbe9ae-c916-4a75-9709-1812989519dc\browser_sandbox\uploads"
    sub.to_csv(os.path.join(SUB_DIR, "v53_no_pl_wide_fp.csv"), index=False)
    sub.to_csv(os.path.join(uploads, "v53_no_pl_wide_fp.csv"), index=False)
    log_result("v53_no_pl_wide_fp", z14_auc, 0.0, 0, f"{len(names)}m non-PL lr_C0.05 + Z1-4 (bare {bare_auc:.6f})")

    # Also build 0.60 * best_z14 + 0.40 * v52_wide_fp
    z14_df = pd.read_csv(os.path.join(fork_dir, "submission_best_z14.csv"))
    v52_df = pd.read_csv(os.path.join(SUB_DIR, "v52_wide_fp.csv"))
    nr = lambda a: rankdata(a, method="average") / (len(a) + 1.0)
    zb = 0.60 * logit(np.clip(nr(z14_df["is_fraud"].values), 1e-6, 1.0 - 1e-6)) + 0.40 * logit(np.clip(nr(v52_df["is_fraud"].values), 1e-6, 1.0 - 1e-6))
    bp = rankdata(zb, method="average") / len(zb)
    bdf = pd.DataFrame({"id": test["id"].values, "is_fraud": bp})
    assert bdf.shape == (299984, 2) and bdf.isna().sum().sum() == 0
    bdf.to_csv(os.path.join(SUB_DIR, "blend_z14_60_v52_40.csv"), index=False)
    bdf.to_csv(os.path.join(uploads, "blend_z14_60_v52_40.csv"), index=False)
    print("Saved & staged v53_no_pl_wide_fp.csv and blend_z14_60_v52_40.csv", flush=True)
