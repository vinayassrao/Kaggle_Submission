"""Shared gate for the final-day stack experiments.

Every stack variant is scored on the same 3 x 5-fold splits (StratifiedKFold seeds 43/44/45),
giving one AUC per split. A candidate beats a baseline only if
  1. its mean gain over the baseline is larger than the spread (max - min) of its 3 split means, and
  2. it beats the baseline on at least 2 of the 3 splits.
Per-split scores are stored in analysis/split_scores.json so later scripts can gate against them.
"""
import json
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, "analysis", "split_scores.json")
SEEDS = (43, 44, 45)


def splits(y):
    return [list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y)) for s in SEEDS]


def zones(df, flags):
    """Z1-Z4 structural zero-fraud zones, as in v52/v55/v58."""
    mrs, vel = df["merchant_risk_score"].to_numpy(), df["velocity_score"].to_numpy()
    f8 = (df[flags].sum(1).to_numpy() + (df["cvv_retry_count"].to_numpy() > 0).astype(int)
          + (df["prior_disputes"].to_numpy() > 0).astype(int))
    return ((mrs < 13.1) | ((vel <= 4.1) & (mrs <= 20.0)) | ((f8 == 0) & (vel <= 4.1) & (mrs <= 33.8))
            | ((f8 == 0) & (vel <= 6.0) & (mrs <= 25.0)))


def load_scores():
    if os.path.exists(SCORES):
        with open(SCORES) as f:
            return json.load(f)
    return {}


def save_score(name, per_split):
    d = load_scores()
    d[name] = [float(x) for x in per_split]
    os.makedirs(os.path.dirname(SCORES), exist_ok=True)
    with open(SCORES, "w") as f:
        json.dump(d, f, indent=1)


def check(cand, base):
    """Return (passed, text) for candidate vs baseline per-split AUC lists."""
    cand, base = np.asarray(cand, float), np.asarray(base, float)
    gain = cand.mean() - base.mean()
    spread = cand.max() - cand.min()
    wins = int((cand > base).sum())
    ok = (gain > spread) and (wins >= 2)
    txt = (f"mean {cand.mean():.6f} vs {base.mean():.6f} (gain {gain:+.6f}, spread {spread:.6f}), "
           f"wins {wins}/3 -> {'PASS' if ok else 'FAIL'}")
    return ok, txt
