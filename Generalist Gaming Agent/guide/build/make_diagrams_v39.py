"""Plot validated Sopwith Back scores by run, duration and evaluation seed."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    build = Path(__file__).resolve().parent
    with (build.parents[1] / "v39_results.csv").open(encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["qualified"] == "True"]
    runs = list(dict.fromkeys(row["run"] for row in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, max(3.2, 1.8 + 0.56 * len(runs))),
                             sharey=True)
    palette = {"a": "#126C69", "b": "#985020"}
    for ax, field, title in zip(axes, ("raw_best", "final"), ("Peak points", "Final points")):
        for row in rows:
            seed = row["seed"]
            y = runs.index(row["run"]) + (-0.15 if seed == "a" else 0.15)
            value = float(row[field])
            ax.plot(value, y, "o", color=palette[seed], markersize=5)
            ax.annotate(f"{value:g}", (value, y), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.set_title(title)
        ax.axvline(0, color="#A1A4A6", linewidth=0.8, zorder=0)
        ax.grid(axis="x", alpha=0.17)
        ax.spines[["top", "right", "left"]].set_visible(False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.2)
    axes[0].set_yticks(range(len(runs)), [run.replace("_", " ") for run in runs])
    axes[0].set_ylim(len(runs) - 0.5, -0.5)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label="Seed " + seed.upper())
               for seed, color in palette.items()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Sopwith Back · completed episodes meeting the playback cutoff")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(build / "images" / "v39.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
