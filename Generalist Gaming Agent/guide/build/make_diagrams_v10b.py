"""Draw changes on the same scored games at two episode lengths."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(7, 3.6))
for mins, offset, color in [(2, .18, "#117a78"), (10, -.18, "#ac5a24")]:
    with (root.parents[1] / f"v10b_screen_{mins}m.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["delta"]]
    games = sorted({r["game"] for r in rows})
    values = [mean(float(r["delta"]) for r in rows if r["game"] == g) for g in games]
    ax.barh([i + offset for i in range(len(games))], values, height=.34,
            color=color, label=f"{mins} minutes")
ax.set_yticks(range(len(games)), [g.replace("_", " ").title() for g in games])
ax.axvline(0, color="#718096", lw=1)
ax.set(title="V10b compared with v6 on the same six games", xlabel="Mean score change over two seeds")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(root / "images" / "v10b.png", dpi=150)
plt.close(fig)
