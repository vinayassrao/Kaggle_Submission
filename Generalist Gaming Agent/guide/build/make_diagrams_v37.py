"""Plot only the diagnostic measurements, including the playback cutoff."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
with (base.parents[1] / "v37_diagnostics.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for seed, offset, color in (("a", -.18, "#117a78"), ("b", .18, "#465a95")):
    pair = [r for r in rows if r["seed"] == seed and r["agent"] == "v37d_rescue"]
    for ax, field in zip(axes, ("raw_best", "speed")):
        bars = ax.bar([offset, 1 + offset], [float(r[field]) for r in pair],
                      .34, color=color, label="Seed " + seed.upper())
        ax.bar_label(bars, padding=3)
for ax in axes:
    ax.set_xticks([0, 1], ["2 minutes", "10 minutes"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)
axes[0].set_title("Peak points")
axes[0].set_ylim(0, 530)
axes[1].set_title("Playback speed")
axes[1].set_ylim(0, 1.15)
axes[1].axhline(.95, linestyle="--", color="#a44224")
axes[1].text(.5, .99, "Required 0.95×", ha="center", color="#a44224")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.suptitle("Backspace Figadore · v37d · provisional measurements")
fig.tight_layout(rect=(0, .08, 1, 1))
fig.savefig(base / "images" / "v37.png", dpi=150)
