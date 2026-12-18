"""Chart the two measured trajectories from the same transfer on seed A."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root.parents[1] / 'v13_trajectory.csv').open() as stream:
    data = [r for r in csv.DictReader(stream) if r['release_frame'] == '4380']
fig, ax = plt.subplots(figsize=(8, 4.2))
for run, color, title in [('v13_dense', '#ac5a24', 'V13 · original power'),
                          ('v13b_golf_10m', '#117a78', 'V13b · stronger retry')]:
    points = [(float(r['seconds_after_release']), float(r['distance_to_goal_rim_px']))
              for r in data if r['run'] == run]
    t, d = min(points, key=lambda p: p[1])
    ax.plot(*zip(*points), '.-', color=color, label=title, markersize=4)
    ax.annotate(f'{d:.1f} px', xy=(t, d), xytext=(6, 9), textcoords='offset points',
                color=color, weight='bold')
ax.set(title='Gravity Golf  /  Seed A, hole 8, second transfer',
       xlabel='Seconds after release  ·  50 ms between frames',
       ylabel='Ball centre to target rim (pixels)', ylim=(0, 110))
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=.2)
ax.legend(loc='lower right', frameon=False)
fig.tight_layout()
fig.savefig(root / 'images' / 'v13.png', dpi=150)
plt.close(fig)
