"""v37 - Wide Pairwise Sparse GLM (10-fold L2 Logistic Regression).
Expands v19_sparse_glm_10f (62,172 cols -> 0.95035) by adding:
  - One-hot encodings of all 13 GLM_PAIRS (kmat[:, 60:73], min_frequency=10)
  - High-signal pairwise discrete/binned interactions among top drivers (min_frequency=10)
  - All 73 TE logits at BOTH smooth=20 and smooth=100 (146 TE logits total)
Runs 10-fold StratifiedKFold(10, seed=42) + full-data refit.
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from common import CATS, DATA, FLAGS, NUMS, OOF_DIR, SUB_DIR, TARGET, load, log_result
from fe_keys import FEATS, build_key_store, encode_keys, safe_logit

NAME = "v37_wide_glm_10f"
NF = 10

t0 = time.time()
train, test, y = load()
n = len(train)
TEST_ROWS = np.arange(n, n + len(test))
knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
full_df = pd.concat([train[FEATS], test[FEATS]], ignore_index=True)

# Base continuous + splines
num = full_df[NUMS].astype(np.float64).copy()
for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn"):
    num[c] = np.log1p(num[c].clip(lower=0))
Z = StandardScaler().fit_transform(num)

# Build extra pairwise categorical interaction codes for wide sparse OHE
q10_risk = pd.qcut(full_df["merchant_risk_score"], 10, labels=False, duplicates="drop").astype(np.int32)
q10_vel = pd.qcut(full_df["velocity_score"], 10, labels=False, duplicates="drop").astype(np.int32)
q10_amt = pd.qcut(full_df["amount_usd"], 10, labels=False, duplicates="drop").astype(np.int32)
q10_hrs = pd.qcut(full_df["hours_since_last_txn"], 10, labels=False, duplicates="drop").astype(np.int32)
flag_sum = full_df[FLAGS].sum(axis=1).to_numpy(np.int32)
vel_zero = (full_df["velocity_score"] == 0).to_numpy(np.int32)

# Factorize discrete columns to int32 for fast arithmetic pairing
disc = {
    "auth": pd.factorize(full_df["auth_method"], sort=False)[0],
    "mcat": pd.factorize(full_df["merchant_category"], sort=False)[0],
    "cvv": full_df["cvv_retry_count"].to_numpy(np.int32),
    "newm": full_df["is_new_merchant"].to_numpy(np.int32),
    "forn": full_df["is_foreign_transaction"].to_numpy(np.int32),
    "vpn": full_df["used_vpn"].to_numpy(np.int32),
    "ipm": full_df["ip_country_mismatch"].to_numpy(np.int32),
    "bilm": full_df["billing_shipping_mismatch"].to_numpy(np.int32),
    "age": pd.factorize(full_df["customer_age"], sort=False)[0],
    "risk10": q10_risk,
    "vel10": q10_vel,
    "amt10": q10_amt,
    "hrs10": q10_hrs,
    "fsum": flag_sum,
    "vzero": vel_zero,
}
PAIR_DEFS = [
    ("auth", "cvv"), ("auth", "newm"), ("auth", "fsum"), ("auth", "risk10"), ("auth", "vel10"),
    ("cvv", "newm"), ("cvv", "fsum"), ("cvv", "risk10"), ("cvv", "vel10"),
    ("mcat", "auth"), ("mcat", "forn"), ("mcat", "bilm"), ("mcat", "ipm"), ("mcat", "newm"),
    ("risk10", "vel10"), ("risk10", "fsum"), ("vel10", "fsum"), ("hrs10", "risk10"),
    ("ipm", "bilm"), ("vpn", "ipm"), ("vzero", "risk10"), ("age", "cvv"), ("age", "auth"),
]
pair_mat = np.empty((len(full_df), len(PAIR_DEFS)), dtype=np.int32)
for j, (a, b) in enumerate(PAIR_DEFS):
    ca, cb = disc[a], disc[b]
    stride = int(cb.max()) + 1
    pair_mat[:, j] = pd.factorize(ca * stride + cb, sort=False)[0]

M = sparse.hstack([
    sparse.csr_matrix(Z, dtype=np.float32),
    sparse.csr_matrix(full_df[FLAGS].to_numpy(np.float32)),
    OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit_transform(full_df[CATS].astype(str)),
    sparse.csr_matrix(SplineTransformer(n_knots=8, degree=3, knots="quantile").fit_transform(Z), dtype=np.float32),
    OneHotEncoder(handle_unknown="ignore", min_frequency=5, dtype=np.float32).fit_transform(kmat[:, :len(NUMS)]),
    OneHotEncoder(handle_unknown="ignore", min_frequency=5, dtype=np.float32).fit_transform(kmat[:, 24:60]),
    OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32).fit_transform(kmat[:, 60:73]),
    OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32).fit_transform(pair_mat),
]).tocsr()
print(f"Wide sparse matrix: {M.shape} (built in {time.time() - t0:.1f}s)", flush=True)


def te_feats(tr_idx, va_idx):
    Ea20, Eb20, Et20 = encode_keys(kmat, ncat, y, n, tr_idx, va_idx, smooth=20.0, teseed=0)
    Ea100, Eb100, Et100 = encode_keys(kmat, ncat, y, n, tr_idx, va_idx, smooth=100.0, teseed=2)
    Za = np.hstack([safe_logit(Ea20), safe_logit(Ea100)])
    Zt = np.hstack([safe_logit(Et20), safe_logit(Et100)])
    Zb = np.hstack([safe_logit(Eb20), safe_logit(Eb100)]) if Eb20 is not None else None
    sc = StandardScaler().fit(Za)
    return sc.transform(Za).astype(np.float32), (sc.transform(Zb).astype(np.float32) if Zb is not None else None), sc.transform(Zt).astype(np.float32)


folds = list(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(n), y))
oof = np.zeros(n); tmean = np.zeros(len(test))
for k, (tr, va) in enumerate(folds):
    Za, Zb, Zt = te_feats(tr, va)
    D = lambda rows, Z_te: sparse.hstack([M[rows], sparse.csr_matrix(Z_te, dtype=np.float32)]).tocsr()
    clf = LogisticRegression(C=0.01, solver="lbfgs", max_iter=3000, tol=1e-6).fit(D(tr, Za), y[tr])
    pv = clf.predict_proba(D(va, Zb))[:, 1]
    pt = clf.predict_proba(D(TEST_ROWS, Zt))[:, 1]
    oof[va] = pv; tmean += pt / NF
    print(f"  {NAME} fold {k + 1}: AUC {roc_auc_score(y[va], pv):.5f} (n_iter {clf.n_iter_[0]}) {time.time() - t0:.0f}s", flush=True)

fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
auc = roc_auc_score(y, oof)
print(f"{NAME}: CV AUC {auc:.5f} | folds {np.round(fa, 5)} | {time.time() - t0:.0f}s", flush=True)
np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), tmean)

# Full refit
Za, _, Zt = te_feats(None, None)
D = lambda rows, Z_te: sparse.hstack([M[rows], sparse.csr_matrix(Z_te, dtype=np.float32)]).tocsr()
clf = LogisticRegression(C=0.01, solver="lbfgs", max_iter=3000, tol=1e-6).fit(D(np.arange(n), Za), y)
full = clf.predict_proba(D(TEST_ROWS, Zt))[:, 1]
np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), full)

ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
pd.DataFrame({"id": ids, TARGET: full}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
log_result(NAME, auc, np.std(fa), time.time() - t0,
           f"Wide pairwise sparse L2 LogReg C=0.01 on {M.shape[1]} cols (exact+digit+36 pair one-hots, splines) + 146 TE logits (m20+m100)")
