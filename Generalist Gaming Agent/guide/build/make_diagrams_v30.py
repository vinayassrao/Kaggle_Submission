"""Rebuild the Space Invaders Reimagined matched score chart from validated episodes."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root.parents[1] / "v30_results.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
for ax, field, title in zip(axes, ['raw_best','speed'], ['Wave reached','Playback speed (×)']):
    minutes = 10
    versions = list(dict.fromkeys(r["agent"].split("_")[0] for r in rows if float(r["minutes"]) == minutes))
    for seed, dx, color in (("a", -.18, "#117a78"), ("b", .18, "#465a95")):
        group = [r for r in rows if r["seed"] == seed and float(r["minutes"]) == minutes]
        scores = {r["agent"].split("_")[0]: float(r[field]) for r in group}
        x = [i+dx for i, key in enumerate(versions) if key in scores]
        bars = ax.bar(x, [scores[key] for key in versions if key in scores],
                      .34, color=color, label="Seed "+seed.upper())
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_xticks(range(len(versions)), versions)
    peak = max([float(r[field]) for r in rows if float(r["minutes"]) == minutes] or [1])
    ax.set_ylim(0, max(1, peak)*1.2)
    ax.set_title(title)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)


fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.suptitle("Space Invaders Reimagined · 10 minutes")
fig.tight_layout(rect=(0, .08, 1, 1))
fig.savefig(root / "images" / "v30.png", dpi=150)
