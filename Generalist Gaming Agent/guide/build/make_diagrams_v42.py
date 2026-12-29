"""Plot local Backspace Figadore playback from the measured episode ledger."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


build = Path(__file__).resolve().parent
with (build.parents[1] / "v42_results.csv").open(encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))

fig, panels = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
for ax, minutes, title in zip(panels, (0.75, 10), ("45 game seconds · seed A", "600 game seconds · both seeds")):
    trials = [row for row in rows if float(row["minutes"]) == minutes]
    for i, row in enumerate(trials):
        rate = float(row["speed"])
        color = "#126C69" if row["capture"] != "stock" else "#667891"
        ax.barh(i, rate, color=color)
        ax.text(rate + 0.015, i, f"{rate:.3f}", va="center", fontsize=9)
    labels = [r["configuration"] if minutes < 1 else f'{r["configuration"]} · {r["seed"].upper()}' for r in trials]
    ax.set_yticks(range(len(trials)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0.95, color="#923E28", linestyle="--", linewidth=1.2)
    ax.set_xlim(0, max(1.13, max(float(r["speed"]) for r in trials) + 0.15))
    ax.set_xlabel("Game seconds per wall second")
    ax.set_title(title, fontsize=11)
fig.suptitle("Backspace Figadore playback · dashed line marks the 0.95× cutoff")
fig.savefig(build / "images/v42.png", dpi=150)
plt.close(fig)
