"""Plot playback speeds for each Star Crasher attempt recorded in the ledger."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    build = Path(__file__).resolve().parent
    with (build.parents[1] / "v40_results.csv").open(encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row["speed"]]
    labels = [f"{row['run']} · {row['seed'].upper()}" for row in rows]
    speeds = [float(row["speed"]) for row in rows]
    colors = ["#126C69" if row["qualified"] == "True" else "#985020" for row in rows]
    fig, ax = plt.subplots(figsize=(9, max(3, 1.4 + len(rows) * 0.36)))
    ax.barh(range(len(rows)), speeds, color=colors)
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.axvline(0.95, color="#444", linestyle="--", label="Playback cutoff (0.95×)")
    ax.set_xlim(0, max(1.02, max(speeds) + 0.10))
    ax.set_xlabel("Playback speed (game seconds per real second)")
    for index, speed in enumerate(speeds):
        ax.text(speed + 0.005, index, f"{speed:.3f}", va="center", fontsize=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(build / "images" / "v40.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
