"""v33 DIAGNOSTIC (no model training, writes no submission).
Research insight (elevenp1gff, self-reimplemented): progressive left-digit-prefix target encoding at ~7 depths,
alpha=100 m-estimate smoothing, is their main self-built lever (+0.0026). We already digit-encode the same 6
high-cardinality float columns, but with 6 fixed truncations {int,int10,tenths,cents,lead1,lead2}, not progressive
prefixes. This probe measures, purely in-fold (leak-safe), whether progressive prefixes carry OOF-AUC signal beyond
our current keys. Decides if the v34 refit is worth running. Nothing is copied; keys are built from scratch here.
"""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km",
          "account_balance_usd", "velocity_score", "merchant_risk_score"]
ALPHA = 100.0
tr = pd.read_csv("data/train.csv"); y = tr["is_fraud"].to_numpy(np.float64); n = len(y)
prior = y.mean()
sk = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))

def oof_te(codes, nl, smooth):
    """Leak-safe OOF smoothed fraud rate for integer-coded keys (train rows only)."""
    out = np.empty(n)
    for trn, va in sk:
        s = np.bincount(codes[trn], weights=y[trn], minlength=nl)
        c = np.bincount(codes[trn], minlength=nl)
        rate = (s + prior * smooth) / (c + smooth)
        out[va] = rate[codes[va]]
    return out

def codes_of(series):
    c, _ = pd.factorize(series, sort=False)
    return c.astype(np.int64), int(c.max()) + 1

# ---- current scheme: 6 truncations per float column (mirrors fe_keys) ----
def current_keys(col):
    v = tr[col].to_numpy(np.float64)
    units = np.rint(v * 100).astype(np.int64)
    s = pd.Series(np.round(v, 2)).map(lambda x: f"{abs(x):.2f}")
    digits = s.str.replace(".", "", regex=False)
    intlen = s.str.split(".").str[0].str.len().to_numpy()
    lead1 = (intlen.astype(str) + ":" + digits.str[:1]).to_numpy()
    lead2 = (intlen.astype(str) + ":" + digits.str[:2]).to_numpy()
    return {"int": units // 100, "int10": units // 1000, "tenths": units // 10,
            "cents": units % 100, "lead1": lead1, "lead2": lead2}

# ---- progressive left-digit prefixes, depths 1..7 (built from the digit string) ----
def prefix_keys(col, depths=7):
    v = tr[col].to_numpy(np.float64)
    s = pd.Series(np.round(v, 2)).map(lambda x: f"{abs(x):.2f}")      # e.g. "42.86"
    digits = s.str.replace(".", "", regex=False)                      # "4286"
    intlen = s.str.split(".").str[0].str.len().to_numpy()             # scale marker
    out = {}
    for d in range(1, depths + 1):
        pref = digits.str[:d]
        # prepend integer-length so "4" in 42.86 differs from "4" in 4.00
        out[f"p{d}"] = (intlen.astype(str) + ":" + pref).to_numpy()
    return out

def auc_of(keydict, smooth):
    aucs = {}
    for name, raw in keydict.items():
        codes, nl = codes_of(pd.Series(raw))
        te = oof_te(codes, nl, smooth)
        aucs[name] = roc_auc_score(y, te)
    return aucs

def combined_auc(keydicts, smooth):
    """OOF AUC of a LogReg over the logit of each key's OOF-TE feature (leak-safe: 2nd-level nested)."""
    feats = []
    for kd in keydicts:
        for name, raw in kd.items():
            codes, nl = codes_of(pd.Series(raw))
            te = np.clip(oof_te(codes, nl, smooth), 1e-6, 1 - 1e-6)
            feats.append(np.log(te / (1 - te)))
    X = np.column_stack(feats)
    pred = np.zeros(n)
    for trn, va in sk:
        pred[va] = LogisticRegression(C=0.1, max_iter=500).fit(X[trn], y[trn]).decision_function(X[va])
    return roc_auc_score(y, pred), X.shape[1]

print(f"prior={prior:.5f}  n={n}")
cur_all, pre_all = [], []
print("\n--- single-feature OOF AUC per column (smooth=alpha=100) ---")
print(f"{'column':24s} | current best(key)        | prefix best(depth)")
for col in FLOATS:
    ck = current_keys(col); pk = prefix_keys(col)
    ca = auc_of(ck, ALPHA); pa = auc_of(pk, ALPHA)
    cb = max(ca, key=ca.get); pb = max(pa, key=pa.get)
    print(f"{col:24s} | {ca[cb]:.5f} ({cb:6s})        | {pa[pb]:.5f} ({pb})")
    cur_all.append(ck); pre_all.append(pk)

print("\n--- combined OOF AUC (LogReg over all per-column key logits) ---")
a_cur, m_cur = combined_auc(cur_all, ALPHA)
a_pre, m_pre = combined_auc(pre_all, ALPHA)
a_both, m_both = combined_auc(cur_all + pre_all, ALPHA)
print(f"current 6-truncation keys : AUC {a_cur:.5f}  ({m_cur} feats)")
print(f"progressive 7-prefix keys : AUC {a_pre:.5f}  ({m_pre} feats)")
print(f"union (current + prefix)   : AUC {a_both:.5f}  ({m_both} feats)")
print(f"\nprefix vs current : {a_pre - a_cur:+.5f}")
print(f"union  vs current : {a_both - a_cur:+.5f}   <- gain available to a v34 refit if > CV noise (~0.0005)")
