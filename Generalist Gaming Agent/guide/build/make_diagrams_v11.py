"""Compare raw Roads distances before proxy clipping."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root.parents[1] / "v11_roads.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, ax = plt.subplots(figsize=(7, 4))
for offset, key, color, label in [(-.25, "v6_raw", "#61748a", "V6"),
                                  (0, "fixed_height_raw", "#ac5a24", "Fixed (2 min only)"),
                                  (.25, "v11_raw", "#117a78", "V11")]:
    ax.bar([i+offset for i, r in enumerate(rows) if r[key]],
           [int(r[key]) for r in rows if r[key]], .23, color=color, label=label)
ax.axhline(1832, color="#334055", linestyle="--", label="Score ceiling")
ax.set_xticks(range(4), [r["minutes"]+" min "+r["seed"].upper() for r in rows])
ax.set(ylabel="Best distance (metres)", title="Roads by duration and seed", ylim=(0, 6000))
ax.legend(ncol=4, fontsize=8, loc="upper center")
fig.tight_layout()
fig.savefig(root / "images" / "v11.png", dpi=150)
plt.close(fig)
