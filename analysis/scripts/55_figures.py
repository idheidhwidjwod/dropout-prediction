"""Figures (vector PDF). Palette from BRIEF; model identity is carried by row labels and marker shapes, not colour alone."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
FIG = os.path.join(ROOT, '..', 'paper', 'figures'); os.makedirs(FIG, exist_ok=True)
INK, MUTED = '#1E293B', '#64748B'
MC = {'M0': '#94A3B8', 'M1': '#E9A23B', 'M2': '#B8741A', 'M3': '#5A4AB8', 'M4': '#3B2F86', 'M5': '#3D6DB9'}
MK = {'M0': 'o', 'M1': 's', 'M2': 'D', 'M3': '^', 'M4': 'v', 'M5': 'P'}
MN = {'M0': 'Position only', 'M1': 'Logistic hazard', 'M2': 'Grouped-time PH', 'M3': 'Gradient-boosted', 'M4': 'Random forest', 'M5': 'GRU sequence'}
EC = {'completed': '#3D6DB9', 'paused': '#E9A23B', 'abandoned': '#5A4AB8', 'censored': '#CBD5E1'}
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
d = load()
ev = json.load(open(os.path.join(OUTD, 'eval_rq1_display.json')))
ex = json.load(open(os.path.join(OUTD, 'eval_rq1_exit.json')))

# Fig 1: hazard by view number and end-type composition
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
hk = pd.DataFrame(ev['hazard_by_k'])
ax[0].plot(hk.kk, hk.obs, color=INK, lw=2, marker='o', ms=4, label='Observed')
ax[0].plot(hk.kk, hk.M3, color=MC['M3'], lw=2, ls='--', label='Gradient-boosted (mean prediction)')
ax[0].set_xlabel('View number in sitting (20 = 20 or later)'); ax[0].set_ylabel('Share of views that end the sitting')
ax[0].set_ylim(0, 0.3); ax[0].set_xticks([1, 5, 10, 15, 20]); ax[0].legend(frameon=False, loc='upper right')
last = d.sort_values('ts').groupby('sitting').tail(1)
last['kk'] = last.k.clip(upper=10)
ct = pd.crosstab(last.kk, last.etype, normalize='index')[['completed', 'paused', 'abandoned', 'censored']]
bottom = np.zeros(len(ct))
for c in ct.columns:
    ax[1].bar(ct.index, ct[c], bottom=bottom, color=EC[c], width=0.8, edgecolor='white', linewidth=1, label=c.capitalize())
    bottom += ct[c].values
ax[1].set_xlabel('Views in the sitting (10 = 10 or more)'); ax[1].set_ylabel('Share of sitting ends'); ax[1].set_ylim(0, 1)
ax[1].legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=0.8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'hazard_endtypes.pdf')); plt.close(fig)

# Fig 2: AUC with CI by model, split and prediction moment
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
order = ['M0', 'M1', 'M2', 'M3', 'M4', 'M5']
for j, (res, title) in enumerate(((ev, 'When the view is shown'), (ex, 'When the view is left'))):
    for i, m in enumerate(order):
        for dy, split, fill in ((0.17, 'cv', True), (-0.17, 'temporal', False)):
            r = res[split][m]; y = len(order) - 1 - i + dy
            ax[j].plot([r['auc_lo'], r['auc_hi']], [y, y], color=MC[m], lw=2)
            ax[j].plot(r['auc'], y, marker=MK[m], ms=6, color=MC[m], mfc=MC[m] if fill else 'white', mew=1.5)
    ax[j].set_title(title, fontsize=8); ax[j].set_xlim(0.62, 0.82); ax[j].set_xlabel('ROC AUC (95% learner-bootstrap CI)')
    ax[j].axvline(res['cv']['M0']['auc'], color=MUTED, lw=0.6, ls=':')
ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([MN[m] for m in order[::-1]])
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], marker='o', color=INK, ls='', mfc=INK), Line2D([], [], marker='o', color=INK, ls='', mfc='white')],
             ['Learner-grouped 5-fold CV', 'Temporal split'], frameon=False, loc='upper center', bbox_to_anchor=(0.55, 1.0), ncol=2)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(FIG, 'auc_models.pdf')); plt.close(fig)

# Fig 3: reliability (display)
fig, ax = plt.subplots(figsize=(3.3, 2.6))
ax.plot([0, 0.6], [0, 0.6], color=MUTED, lw=0.8, ls=':')
for m in ['M0', 'M1', 'M3', 'M5']:
    r = ev['reliability'][m]
    ax.plot(r['p'], r['o'], color=MC[m], marker=MK[m], ms=5, lw=1.5, label=MN[m])
ax.set_xlabel('Mean predicted hazard (decile)'); ax.set_ylabel('Observed share ending'); ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.6)
ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'reliability.pdf')); plt.close(fig)

# Fig 4: permutation importance early vs late (display; current-view family from the exit-time model)
dr = pd.DataFrame(json.load(open(os.path.join(OUTD, 'drivers_rq2_display.json')))['perm'])
dx = pd.DataFrame(json.load(open(os.path.join(OUTD, 'drivers_rq2_exit.json')))['perm'])
dr = pd.concat([dr, dx[dx.family == 'interaction_now']])
fams = ['position', 'interaction_hist', 'content', 'context', 'interaction_now']
fig, ax = plt.subplots(figsize=(3.4, 2.7))
for i, f in enumerate(fams):
    for dy, sub, col in ((0.18, 'early', '#5A4AB8'), (-0.18, 'late', '#E9A23B')):
        r = dr[(dr.family == f) & (dr.subset == sub)].iloc[0]; y = len(fams) - 1 - i + dy
        ax.barh(y, r['mean'], height=0.32, color=col, label=('Views 1-3' if sub == 'early' else 'View 4 on') if i == 0 else None)
        ax.plot([r['lo'], r['hi']], [y, y], color=INK, lw=0.8)
ax.set_yticks(range(len(fams))); ax.set_yticklabels([FAMILY_LABEL[f] + ('*' if f == 'interaction_now' else '') for f in fams[::-1]])
ax.set_xlabel('AUC drop when permuted'); ax.set_xlim(-0.01, 0.22); ax.axvline(0, color=MUTED, lw=0.6)
ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.35, 1.0), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'importance.pdf')); plt.close(fig)

# Fig 5: return delay ECDF
S = pd.read_csv(os.path.join(DATA, 'sittings.csv.gz')); S = S[S.sitting.isin(d.sitting)]
rh = np.sort(S.loc[S.etype == 'paused', 'return_h'].values)
fig, ax = plt.subplots(figsize=(3.3, 2.2))
ax.step(rh, np.arange(1, len(rh) + 1) / len(rh), color=EC['paused'], lw=2, where='post')
ax.set_xscale('log'); ax.set_xlabel('Hours until the learner returns (log scale)'); ax.set_ylabel('Cumulative share of returns')
for x, lab in ((1, '1 h'), (24, '1 day'), (168, '1 week')): ax.axvline(x, color=MUTED, lw=0.6, ls=':'); ax.text(x * 1.1, 0.04, lab, color=MUTED, fontsize=7)
ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'return_delay.pdf')); plt.close(fig)
# Fig 6: decision view of the abandonment hazard (net benefit by threshold; recall and precision by share flagged)
dc = json.load(open(os.path.join(OUTD, 'decision.json')))
da = d[d.etype != 'censored'].reset_index(drop=True); ya = ((da.end == 1) & (da.etype == 'abandoned')).astype(int).values
ca = pd.read_csv(os.path.join(DATA, 'pred_cv_abandon_display.csv.gz'))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
th = np.array(dc['curves']['threshold'])
ax[0].plot(th, dc['curves']['all'], color=MC['M1'], lw=1.5, ls='--', label='Flag every view')
ax[0].plot(th, dc['curves']['pos'], color=MC['M0'], lw=1.5, marker=MK['M0'], ms=3, markevery=4, label='Position only')
ax[0].plot(th, dc['curves']['rf'], color=MC['M4'], lw=2, marker=MK['M4'], ms=3, markevery=4, label='Random forest')
ax[0].axhline(0, color=MUTED, lw=0.6, label='Flag none')
ax[0].set_xlim(0.02, 0.3); ax[0].set_ylim(-0.01, 0.03); ax[0].set_xlabel('Threshold on predicted abandonment hazard'); ax[0].set_ylabel('Net benefit (per view)')
ax[0].legend(frameon=False, loc='upper right', fontsize=7)
for m, lab in (('M4', 'Random forest'), ('M0', 'Position only')):
    p = ca[m].values; order = np.argsort(-p); cum = np.cumsum(ya[order]); n = np.arange(1, len(p) + 1)
    share = n / len(p); keep = share <= 0.5
    ax[1].plot(share[keep], (cum / ya.sum())[keep], color=MC[m], lw=2, label=f'{lab}: share of abandonments caught')
    ax[1].plot(share[keep], (cum / n)[keep], color=MC[m], lw=1.2, ls=':', label=f'{lab}: precision of the flag')
ax[1].set_xlim(0, 0.5); ax[1].set_ylim(0, 1); ax[1].set_xlabel('Share of views flagged (highest predicted hazard first)'); ax[1].set_ylabel('Share')
ax[1].legend(frameon=False, loc='upper left', fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'decision.pdf')); plt.close(fig)
json.dump({'return_h_min': float(rh.min()), 'return_h_max': float(rh.max()),
           'fig1_k_max_obs': float(hk.obs.max()), 'reliability_max': float(max(max(ev['reliability'][m]['p'] + ev['reliability'][m]['o']) for m in ['M0', 'M1', 'M3', 'M5']))},
          open(os.path.join(OUTD, 'figure_ranges.json'), 'w'), indent=1)
print('figures ok')
