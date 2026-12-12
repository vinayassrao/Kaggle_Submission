"""Plot matched development scores for the current v2 comparison."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parents[1] / "gga_eval" / "runs"


def scores(name):
    with (RUNS / f"v2_dev_{name}_2m" / "episodes.csv").open() as stream:
        return {(r["game"], r["seed"]): float(r["score"]) for r in csv.DictReader(stream) if r["score"]}


baseline, candidate = scores("explorer"), scores("v2")
common = sorted(baseline.keys() & candidate.keys())
fig, ax = plt.subplots(figsize=(5.3, 4.1))
ax.plot([0, 1], [0, 1], color="#718096", lw=1)
ax.scatter([baseline[k] for k in common], [candidate[k] for k in common],
           color="#117a78", alpha=.65, edgecolors="white")
ax.set(xlabel="Original explorer score", ylabel="v2 score", title="Same game and seed, two agents",
       xlim=(-.03, 1.03), ylim=(-.03, 1.03))
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(ROOT / "images" / "paired_scores.png", dpi=150)
plt.close(fig)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
durations = ["Saved 2 minutes", "Checkpoint at 2 minutes", "Final 10 minutes"]
ax.plot(durations, [.2015, .4513, .5941], "o-", color="#ac5a24", label="Random")
ax.plot(durations, [.3598, .3694, .6328], "o-", color="#117a78", label="Explorer")
ax.set(ylabel="Four-game mean score", ylim=(0, .76), title="Episode length changes the comparison")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "images" / "duration.png", dpi=150)
