"""Step 0.5: multi-column exact-match test of train rows against the 20k original.

For every combination of k columns (k = 2..6) drawn from a pool of matchable
columns, each train row is matched to the original rows sharing the same values
on those k columns. For each combination we report:
  - share of train rows with at least one match,
  - train fraud rate when the matched original rows contain a fraud vs not,
  - number of train rows in each group.
A real label leak would show a fraud rate far above the base rate (~2%) on
thousands of matched-to-fraud rows.
Output: analysis/match20k_combos.csv (one row per combination) and a summary.
"""
import itertools
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "analysis")
os.makedirs(OUT, exist_ok=True)

tr = pd.read_csv(os.path.join(HERE, "data", "train.csv"))
og = pd.read_csv(os.path.join(HERE, "orig_20k", "credit_card_fraud_2026.csv"))
og = og[og["is_fraud"].notna()].reset_index(drop=True)
y = tr["is_fraud"].values.astype(np.int8)
base = y.mean()
print(f"train {tr.shape}, original {og.shape}, train base rate {base:.5f}, original base rate {og['is_fraud'].mean():.5f}")

POOL = ["account_balance_usd", "amount_usd", "velocity_score", "merchant_risk_score",
        "hours_since_last_txn", "distance_from_home_km", "merchant_category",
        "time_of_day_hour", "customer_age", "card_age_months"]


def codes(col):
    """Integer codes for one column, shared between train and original."""
    a, b = tr[col], og[col]
    if a.dtype.kind == "f":
        a, b = np.round(a * 100).astype(np.int64), np.round(b * 100).astype(np.int64)
    both = pd.concat([a, b], ignore_index=True)
    c, _ = pd.factorize(both)
    return c[: len(a)].astype(np.int64), c[len(a):].astype(np.int64), int(c.max()) + 1


C = {c: codes(c) for c in POOL}
ogy = og["is_fraud"].values.astype(np.int64)

rows = []
for k in range(2, 7):
    for combo in itertools.combinations(POOL, k):
        kt = np.zeros(len(tr), np.int64)
        ko = np.zeros(len(og), np.int64)
        for c in combo:  # mixed-radix key; fall back to hashing pairs if it would overflow
            t, o, n = C[c]
            if (int(max(kt.max(), ko.max())) + 1) * n > 2**62:  # compress before it could overflow
                _, inv = np.unique(np.concatenate([kt, ko]), return_inverse=True)
                kt, ko = inv[: len(kt)].astype(np.int64), inv[len(kt):].astype(np.int64)
            kt, ko = kt * n + t, ko * n + o
        g = pd.DataFrame({"k": ko, "f": ogy}).groupby("k")["f"].agg(["size", "sum"])
        m = pd.Series(kt).map(g["size"]).fillna(0).values
        f = pd.Series(kt).map(g["sum"]).fillna(0).values
        matched = m > 0
        to_f = matched & (f > 0)
        to_nf = matched & (f == 0)
        rows.append({
            "k": k, "combo": "+".join(combo),
            "share_matched": matched.mean(), "n_matched": int(matched.sum()),
            "n_to_fraud": int(to_f.sum()), "rate_to_fraud": y[to_f].mean() if to_f.any() else np.nan,
            "n_to_nonfraud": int(to_nf.sum()), "rate_to_nonfraud": y[to_nf].mean() if to_nf.any() else np.nan,
            "rate_unmatched": y[~matched].mean() if (~matched).any() else np.nan,
        })
    print(f"k={k} done", flush=True)

res = pd.DataFrame(rows)
res["lift_to_fraud"] = res["rate_to_fraud"] / base
res.to_csv(os.path.join(OUT, "match20k_combos.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 90)
print("\nPer k: combos, median share matched, best lift on >= 1,000 matched-to-fraud rows")
for k, d in res.groupby("k"):
    big = d[d["n_to_fraud"] >= 1000].sort_values("rate_to_fraud", ascending=False)
    top = big.iloc[0] if len(big) else None
    print(f"k={k}: {len(d)} combos, median share matched {d['share_matched'].median():.4f}, "
          f"max share {d['share_matched'].max():.4f}; "
          + (f"best >=1k: {top['combo']} n_to_fraud={top['n_to_fraud']} rate={top['rate_to_fraud']:.4f} "
             f"(lift {top['lift_to_fraud']:.2f}) vs to_nonfraud {top['rate_to_nonfraud']:.4f}" if top is not None else "no combo with >=1k matched-to-fraud rows"))

print("\nTop 15 combos by matched-to-fraud rate with n_to_fraud >= 200:")
print(res[res["n_to_fraud"] >= 200].sort_values("rate_to_fraud", ascending=False).head(15)
      [["k", "combo", "share_matched", "n_to_fraud", "rate_to_fraud", "n_to_nonfraud", "rate_to_nonfraud", "rate_unmatched"]].to_string(index=False))
print("\nTop 10 combos by n_to_fraud with rate >= 10%:")
print(res[res["rate_to_fraud"] >= 0.10].sort_values("n_to_fraud", ascending=False).head(10)
      [["k", "combo", "share_matched", "n_to_fraud", "rate_to_fraud", "rate_to_nonfraud"]].to_string(index=False))
