"""Late-submission diagrams for the beginner guide (images 26-27). Reads results.csv and analysis/late/e2_provenance.csv."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COMP = os.path.dirname(os.path.dirname(HERE))
IMG = os.path.join(HERE, "images")
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, LIGHT_GRAY = "#2a78d6", "#eb6834", "#f0efec"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.family": "DejaVu Sans",
    "font.size": 11, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": INK})


def save(fig, name):
    fig.savefig(os.path.join(IMG, name), dpi=160, bbox_inches="tight"); plt.close(fig)


res = pd.read_csv(os.path.join(COMP, "results.csv")).set_index("iteration")

# 26. CV vs private for the late files ------------------------------------------------------
files = [("v55_wide_fp_stack", "v55 (submitted)", 0.952743, (-30, -22)), ("e1a_v55_nozones", "E1a no zones", None, (-95, 8)),
         ("e1b_v55_mrs128", "E1b narrow zone", None, (-60, 10)), ("e2_clean_cbag", "E2 clean stack", None, (10, -4)),
         ("e3_laps_blend", "E3 forward selection", None, (10, 6))]
fig, ax = plt.subplots(figsize=(8.6, 5.2))
for key, label, cv, off in files:
    r = res.loc[key]
    x = cv if cv is not None else float(r["cv_auc"])
    yv = float(r["private"])
    clean = key.startswith(("e2", "e3"))
    ax.scatter(x, yv, s=110, color=ORANGE if clean else BLUE, zorder=3)
    ax.annotate(label, (x, yv), xytext=off, textcoords="offset points", fontsize=10, color=INK2)
ax.set_xlabel("Cross-validated AUC of the stack (S42 split)")
ax.set_ylabel("Private leaderboard AUC (80% of test)")
ax.set_title("Leaky pool (blue) vs provenance-clean pool (orange)")
ax.text(0.38, 0.58, "Across colours, CV points the wrong way:\nthe leaky pool's CV is inflated.\nv55 sits right of E1b only through in-sample zones;\non private, E1b (narrow zone) wins, as in-fold CV said.",
        transform=ax.transAxes, fontsize=9.5, color=MUTED, va="bottom")
ax.ticklabel_format(useOffset=False, style="plain")
ax.set_ylim(0.94946, 0.94964)
save(fig, "26_late_cv_vs_private.png")

# 27. Provenance audit ------------------------------------------------------------------------
prov = pd.read_csv(os.path.join(COMP, "analysis", "late", "e2_provenance.csv"))
counts = prov["excluded_because"].fillna("").replace("", "kept (clean)").value_counts()
order = ["kept (clean)", "early-stopped / epoch-selected on scored fold", "early stopping not established", "10-fold", "stack output"]
counts = counts.reindex(order).fillna(0).astype(int)
fig, ax = plt.subplots(figsize=(8.6, 3.6))
cols = [ORANGE] + [BLUE] * (len(order) - 1)
ax.barh(range(len(order))[::-1], counts.values, color=cols, height=0.6)
for i, v in enumerate(counts.values):
    ax.text(v + 2, len(order) - 1 - i, str(v), va="center", fontsize=10.5, color=INK)
ax.set_yticks(range(len(order))[::-1]); ax.set_yticklabels(order, fontsize=10)
ax.set_xlabel("Stack members (of 225)")
ax.set_title("Provenance audit of the v55 pool")
ax.grid(axis="y", visible=False)
save(fig, "27_provenance_audit.png")
print("saved 26, 27")
