"""Plot the timing of the late score increase in Asteroid Capitalist."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root.parents[1] / "v17_progress.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.5))
for ax, seed in zip(axes, "ab"):
    for run, label, color, style in [
        ("v16_asteroid_10m", "v16", "#6a778a", "-"),
        ("v17f_flank_10m", "v17f", "#117a78", "-"),
        ("v17f_repeat_10m", "Notebook repeat", "#4854a0", "--"),
    ]:
        points = [(0, 0)] + [(float(r["seconds"])/60, int(r["best"])) for r in rows
                            if r["seed"] == seed and r["run"] == run]
        ax.step(*zip(*points), where="post", color=color, label=label, linestyle=style)
    ax.axhline(5760, linestyle=":", color="#ac601e", label="Reference 5,760")
    ax.set(xlabel="Minutes", title="Seed " + seed.upper(), xlim=(0, 10), ylim=(0, 9200))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
axes[0].set_ylabel("Best dollars earned in a single attempt")
fig.suptitle("Asteroid Capitalist · the late payout changes the result")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, .1, 1, 1))
fig.savefig(root / "images" / "v17.png", dpi=150)
