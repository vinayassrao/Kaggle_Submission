"""Plot screen observations on seed B through the winning shot."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root.parents[1] / "v13f_contact_trace.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["run"] == "v13f_golf_10m"]
points = [(float(r["estimated_x"]), float(r["estimated_y"])) for r in rows
          if float(r["seconds_from_release"]) > 0 and r["estimated_x"]]
fig, ax = plt.subplots(figsize=(6.3, 4))
ax.plot(*zip(*points), "o-", color="#117a78", markersize=3, label="Ball every 50 ms")
ax.scatter(float(rows[0]["marker_x"]), float(rows[0]["marker_y"]),
           color="#ad412e", s=75, marker="X", label="Goal marker")
ax.invert_yaxis()
ax.set_aspect("equal")
ax.set(xlabel="Screen x (pixels)", ylabel="Screen y (pixels)",
       title="Seed B  /  Hole 8 · Last shot before the layout changed")
ax.legend(frameon=False, loc="upper right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(root / "images" / "v13f.png", dpi=150)
plt.close(fig)
