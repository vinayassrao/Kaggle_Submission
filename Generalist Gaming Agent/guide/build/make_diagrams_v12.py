"""Show raw score differences hidden by the local trampoline ceiling."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root.parents[1] / "v12_results.csv").open() as stream:
    peaks = {(r["run"], r["seed"]): int(r["raw_best"]) for r in csv.DictReader(stream)}
tags = ["v6_screen_10m", "v6_trampoline_check_10m", "v12_trampoline_10m",
        "v12_trampoline_repeat_10m", "v12b_trampoline_10m"]
fig, ax = plt.subplots(figsize=(7, 3.7))
for seed, dx, color in [("a", -.18, "#117a78"), ("b", .18, "#ac5a24")]:
    bars = ax.bar([i+dx for i in range(5)], [peaks[tag, seed] for tag in tags],
                  .34, color=color, label="Seed "+seed.upper())
    ax.bar_label(bars)
ax.axhline(4, color="#455060", linestyle="--", label="Proxy ceiling")
ax.set_xticks(range(5), ["v6", "v6 repeat", "v12", "v12 repeat", "v12b"])
ax.set(ylabel="Peak points", title="Fat Kids Trampoline over ten minutes", ylim=(0, 15))
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(root / "images" / "v12.png", dpi=150)
plt.close(fig)
