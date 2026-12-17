"""WP2: report figure of the probability effects computed by 74_wp2_effects.py.

One row per feature: change in the probability of returning (percentage points) between the two scenarios of 74,
with its 95% learner-bootstrap CI. Filled markers: CI excludes 0; hollow markers: CI includes 0.
Reads analysis/output/wp2_effects.json; writes analysis/output/wp2_effects.pdf (for LaTeX) and .png.
"""
import os, sys, re, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import OUTD

BLUE, INK, INK2, GRID = '#2a78d6', '#0b0b0b', '#52514e', '#d9d8d4'
NAMES = {'frequency': 'Frequency', 'guest': 'Guest account', 'first_sitting': 'First sitting (no history)',
         'trial_lesson': 'Public trial lesson', 'no_answer': 'No graded answer', 'length': 'Length',
         'other_lessons': 'Other lessons seen', 'returned_before': 'Already returned before',
         'success_rate': 'Success rate', 'recency': 'Recency', 'ended_on_error': 'Ended on a wrong answer'}
UNITS = {'frequency': 'sittings in past week', 'length': 'views', 'other_lessons': 'lessons',
         'recency': 'days', 'success_rate': ''}

def label(row):
    name = NAMES[row['feature']]
    m = re.search(r'([\d.]+) -> ([\d.]+)', row['scenario'])
    if row['feature'] in UNITS and m:
        lo, hi = (f'{float(v):g}' for v in m.groups())
        return f'{name} ({lo} → {hi} {UNITS[row["feature"]]})'.replace(' )', ')')
    return name

effects = json.load(open(os.path.join(OUTD, 'wp2_effects.json')))['effects']
rows = sorted(effects, key=lambda r: r['effect (points)'])

plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK})
fig, ax = plt.subplots(figsize=(5.0, 3.4))
for i, r in enumerate(rows):
    sig = r['CI excludes 0']
    ax.plot([r['CI low'], r['CI high']], [i, i], color=BLUE, lw=1.5, solid_capstyle='round', zorder=2)
    ax.plot(r['effect (points)'], i, 'o', ms=6, mec=BLUE, mew=1.5, mfc=BLUE if sig else 'white', zorder=3)
ax.axvline(0, color=INK2, lw=0.8, zorder=1)
ax.set_yticks(range(len(rows)), [label(r) for r in rows])
ax.set_xlabel('Change in P(return), percentage points')
ax.set_title('Effect of each feature on returning', fontsize=9)
ax.grid(axis='x', color=GRID, lw=0.6, zorder=0)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(GRID)
ax.tick_params(axis='y', length=0)
ax.plot([], [], 'o', ms=6, mec=BLUE, mew=1.5, mfc=BLUE, label='95% CI excludes 0')
ax.plot([], [], 'o', ms=6, mec=BLUE, mew=1.5, mfc='white', label='95% CI includes 0')
ax.legend(loc='lower right', frameon=False, fontsize=7)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUTD, f'wp2_effects.{ext}'), dpi=200, bbox_inches='tight')
print('written:', os.path.join(OUTD, 'wp2_effects.pdf'), 'and .png')
