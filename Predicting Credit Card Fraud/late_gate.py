"""Gate for the late-submission experiments (E1-E6), fixed before any of them was run.

Splits
  S42 = StratifiedKFold(5, shuffle=True, random_state=42)  primary (the community split)
  S7  = StratifiedKFold(5, shuffle=True, random_state=7)   second split
A stacker / zone rule is refitted inside each training fold of a split; its validation-fold scores are
ranked to [0, 1] within the fold (as v55 did) and pooled into one out-of-fold (OOF) vector.

A candidate passes against a baseline only if ALL of these hold:
  1. S42 pooled AUC gain > control gain. For a change that adds members, the control is the same
     pipeline with a near-copy of the strongest existing member added (copy control). For a change
     with no natural copy (zones, combiner swaps) the control gain is 0.
  2. S42: the candidate is better on at least 4 of the 5 validation folds.
  3. S42: paired bootstrap (1000 Poisson-weighted resamples of rows, the same weights for both
     files) gives a 95% lower bound of the AUC gain above 0.
  4. S7: pooled gain > control gain and better on at least 4 of 5 folds.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

SEED_MAIN, SEED_SECOND = 42, 7
N_BOOT = 1000


def split(y, seed):
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def fold_ids(y, seed):
    f = np.empty(len(y), np.int8)
    for k, (_, va) in enumerate(split(y, seed)):
        f[va] = k
    return f


def r01_by_fold(pred, folds):
    from scipy.stats import rankdata
    out = np.empty(len(pred))
    for k in np.unique(folds):
        m = folds == k
        out[m] = (rankdata(pred[m]) - 1) / (m.sum() - 1)
    return out


class _AUC:
    """Weighted AUC with ties counted as 1/2; precomputes the sort so bootstraps are O(n)."""

    def __init__(self, s, y):
        o = np.argsort(s, kind="mergesort")
        ss = s[o]
        self.starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        self.pos = (y[o] == 1).astype(np.float64)
        self.o = o

    def __call__(self, w=None):
        w = np.ones(len(self.o)) if w is None else w[self.o]
        wp = np.add.reduceat(w * self.pos, self.starts)
        wn = np.add.reduceat(w * (1 - self.pos), self.starts)
        below = np.cumsum(wn) - wn
        return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def auc(s, y):
    return _AUC(np.asarray(s, np.float64), y)()


def fold_aucs(s, y, folds):
    return [auc(s[folds == k], y[folds == k]) for k in range(5)]


def paired_bootstrap(cand, base, y, n_boot=N_BOOT, seed=0):
    a, b = _AUC(np.asarray(cand, np.float64), y), _AUC(np.asarray(base, np.float64), y)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for i in range(n_boot):
        w = rng.poisson(1.0, len(y)).astype(np.float64)
        d[i] = a(w) - b(w)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def compare(cand, base, y, folds, control_gain=0.0, boot=True):
    """Gain stats of cand vs base OOF on one split."""
    g = auc(cand, y) - auc(base, y)
    fc, fb = fold_aucs(cand, y, folds), fold_aucs(base, y, folds)
    wins = int(sum(c > b for c, b in zip(fc, fb)))
    out = dict(cand=auc(cand, y), base=auc(base, y), gain=g, wins=wins, control=control_gain,
               fold_gains=[c - b for c, b in zip(fc, fb)])
    if boot:
        out["ci"] = paired_bootstrap(cand, base, y)
    return out


def gate(main, second):
    """main / second: dicts from compare() on S42 / S7 (main must include the bootstrap)."""
    c1 = main["gain"] > main["control"]
    c2 = main["wins"] >= 4
    c3 = main["ci"][0] > 0
    c4 = (second["gain"] > second["control"]) and second["wins"] >= 4
    ok = c1 and c2 and c3 and c4
    txt = (f"S42 gain {main['gain']:+.6f} (control {main['control']:+.6f}) wins {main['wins']}/5 "
           f"CI [{main['ci'][0]:+.6f}, {main['ci'][1]:+.6f}] | S7 gain {second['gain']:+.6f} "
           f"wins {second['wins']}/5 -> {'PASS' if ok else 'FAIL'} "
           f"[{'Y' if c1 else 'n'}{'Y' if c2 else 'n'}{'Y' if c3 else 'n'}{'Y' if c4 else 'n'}]")
    return ok, txt
