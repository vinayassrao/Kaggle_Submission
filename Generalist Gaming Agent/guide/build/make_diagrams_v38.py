"""Draw the Far From Ground Control score and playback comparisons."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    build = Path(__file__).resolve().parent
    with (build.parents[1] / "v38_results.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    labels = list(dict.fromkeys(row["run"] for row in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.5, 1.8 + 0.55 * len(labels))),
                             sharey=True)
    for seed, offset, color in (("a", -0.16, "#147D76"), ("b", 0.16, "#526BA2")):
        measurements = [row for row in rows if row["seed"] == seed]
        positions = [labels.index(row["run"]) + offset for row in measurements]
        for ax, key in zip(axes, ("raw_best", "speed")):
            values = [float(row[key]) for row in measurements]
            bars = ax.barh(positions, values, height=0.28, color=color,
                           label="Seed " + seed.upper())
            ax.bar_label(bars, fmt="%g", padding=3, fontsize=8)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    axes[0].set_title("Best raw score")
    axes[1].set_title("Playback speed")
    axes[1].axvline(0.95, color="#9D493C", linestyle="--", label="0.95× cutoff")
    for ax in axes:
        ax.set_xlim(0, ax.get_xlim()[1] * 1.17)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False)
    fig.suptitle("Far From Ground Control")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(build / "images" / "v38.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
