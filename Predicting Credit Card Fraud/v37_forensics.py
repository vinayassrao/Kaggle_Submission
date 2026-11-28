"""v37_forensics: Deep check for untapped signal in train.csv (699,960 rows).
Tests:
  1) Cross-feature predictability & residuals: train fast LightGBM regressors to predict top features
     (merchant_risk_score, velocity_score, hours_since_last_txn, amount_usd, customer_age, account_balance_usd)
     from the remaining 23 features (on Fold 0), and check if the residual (actual - predicted) correlates with is_fraud
     or adds AUC on top of v34_stack_oof!
  2) Exact decimal/trailing-digit/quantization patterns and pairwise ratios/products/differences.
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import CATS, FLAGS, NUMS, OOF_DIR, load, raw_features

t0 = time.time()
train, test, y = load()
n = len(y)
X, _ = raw_features(train, test)
v34_oof = np.load(os.path.join(OOF_DIR, "v34_stack_oof.npy"))
tr, va = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))[0]
v34_res = y[va] - v34_oof[va]
print(f"Fold 0 v34_stack_oof AUC: {roc_auc_score(y[va], v34_oof[va]):.5f}", flush=True)

# 1. Feature reconstruction residuals on Fold 0
TARGETS = ["merchant_risk_score", "velocity_score", "hours_since_last_txn", "amount_usd", "customer_age", "account_balance_usd", "distance_from_home_km"]
print("\n=== 1. CROSS-FEATURE RECONSTRUCTION RESIDUALS ===")
for col in TARGETS:
    feats = [c for c in X.columns if c != col]
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                          colsample_bytree=0.7, subsample=0.8, random_state=42, verbose=-1, n_jobs=-1)
    m.fit(X.iloc[tr][feats], train[col].iloc[tr])
    pred_va = m.predict(X.iloc[va][feats])
    resid = train[col].iloc[va].to_numpy() - pred_va
    r2 = 1.0 - np.var(resid) / np.var(train[col].iloc[va].to_numpy())
    corr_y = np.corrcoef(resid, y[va])[0, 1]
    corr_res = np.corrcoef(resid, v34_res)[0, 1]
    corr_abs_res = np.corrcoef(np.abs(resid), v34_res)[0, 1]
    print(f"  {col:24s} | R2={r2:.4f} | corr(resid,y)={corr_y:+.5f} | corr(resid,v34_err)={corr_res:+.5f} | corr(|resid|,v34_err)={corr_abs_res:+.5f}", flush=True)

# 2. Check float precision / exact string formatting anomalies in raw CSV
print("\n=== 2. STRING FORMAT / PRECISION CHECK (first 50k rows) ===")
raw_tr = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "train.csv"), dtype=str, nrows=100000)
for c in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]:
    dec_len = raw_tr[c].str.split(".").str[1].fillna("").str.len()
    vc = dec_len.value_counts().to_dict()
    print(f"  {c:24s} decimal lengths: {vc}")
print(f"\nDone in {time.time() - t0:.1f}s")
