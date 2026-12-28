"""Plot matched Backspace Figadore playback rates from the v41 screen."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

build = Path(__file__).resolve().parent
with (build.parents[1] / "v41_results.csv").open(encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
fig, ax = plt.subplots(figsize=(7, 3.3))
for index, row in enumerate(rows):
    speed = float(row["speed"])
    ax.barh(index, speed, color="#126C69" if index < 2 else "#985020")
    ax.text(speed + 0.012, index, f"{speed:.3f}×", va="center")
ax.set_yticks(range(len(rows)), [f"{r['agent']} · {r['seed'].upper()}" for r in rows])
ax.invert_yaxis()
ax.axvline(0.95, color="#444", linestyle="--", label="Qualification (0.95×)")
ax.set_xlim(0, 1.04)
ax.set_xlabel("Playback speed")
ax.legend(loc="lower right", bbox_to_anchor=(1, 1))
fig.tight_layout()
fig.savefig(build / "images/v41.png", dpi=150)
plt.close(fig)
