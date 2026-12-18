"""Rebuild the Jam Off Line matched score chart from validated episodes."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root.parents[1] / "v19_results.csv").open() as f:
    rows = list(csv.DictReader(f))
versions = list(dict.fromkeys(r["agent"].split("_")[0] for r in rows))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, minutes in zip(axes, (2, 10)):
    for seed, dx, color in (("a", -.18, "#117a78"), ("b", .18, "#465a95")):
        group = [r for r in rows if "repeat" not in r["run"] and r["seed"] == seed and float(r["minutes"]) == minutes]
        scores = {r["agent"].split("_")[0]: float(r["raw_best"]) for r in group}
        x = [i+dx for i, key in enumerate(versions) if key in scores]
        bars = ax.bar(x, [scores[key] for key in versions if key in scores],
                      .34, color=color, label="Seed "+seed.upper())
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xticks(range(len(versions)), [k if k in scores else "" for k in versions])
    ax.set_title(f"{minutes} minutes")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)
axes[0].set_ylabel("Best raw score in one episode")
axes[0].set_ylim(0, max(float(r["raw_best"]) for r in rows)*1.18)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.suptitle("Lovely Drive · first paired runs")
fig.tight_layout(rect=(0, .08, 1, 1))
fig.savefig(root / "images" / "v19.png", dpi=150)
