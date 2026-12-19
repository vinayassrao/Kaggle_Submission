"""Plot paired Ranger Down results in seed order."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root.parents[1] / "v20e_results.csv").open() as source:
    rows = list(csv.DictReader(source))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, field, title in zip(axes, ("raw_best", "first_reference_s"),
                            ("Peak items in ten minutes", "Seconds to 12 items (lower is faster)")):
    for name, shift, color in (("v20d", -.18, "#117a78"), ("v20e", .18, "#465a95")):
        values = {r["seed"]: float(r[field]) for r in rows if r["agent"].startswith(name)}
        bars = ax.bar([i + shift for i in range(3)], [values[s] for s in "abc"],
                      .34, color=color, label=name)
        ax.bar_label(bars, fmt="%g", padding=3)
    ax.set_xticks(range(3), ["A", "B", "C"])
    ax.set_title(title)
    ax.margins(y=.17)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, .08, 1, 1))
fig.savefig(root / "images" / "v20e.png", dpi=150)
