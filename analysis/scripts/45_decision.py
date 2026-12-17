"""Decision view of the abandonment hazard (26 Oct 2026): what a flag at display time would do.
Uses the cached out-of-fold predictions of the cause-specific abandonment models (pred_cv_abandon_display.csv.gz):
net benefit by threshold (decision-curve analysis) against flag-all and flag-none, and operating points when the
top 5/10/20% of views by predicted abandonment hazard are flagged (who gets flagged, what is caught)."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
d = load(); d = d[d.etype != 'censored'].reset_index(drop=True)
y = ((d.end == 1) & (d.etype == 'abandoned')).astype(int).values
cv = pd.read_csv(os.path.join(DATA, 'pred_cv_abandon_display.csv.gz'))
assert len(cv) == len(d) and (cv.y.values == y).all()
prev = float(y.mean()); res = {'n_views': int(len(d)), 'n_abandon_views': int(y.sum()), 'prevalence': prev}
# end class of each view: abandoned end / paused end / completed end / continues
endclass = np.where(d.end == 0, 'continue', d.etype.values)
TH = np.round(np.arange(0.02, 0.61, 0.01), 2)
def nb(p, t):
    f = p >= t; tp = float((f & (y == 1)).sum()) / len(y); fp = float((f & (y == 0)).sum()) / len(y)
    return tp - fp * t / (1 - t)
curves = {'threshold': TH.tolist(), 'all': [prev - (1 - prev) * t / (1 - t) for t in TH]}
for m, n in (('M4', 'rf'), ('M3', 'gb'), ('M1', 'log'), ('M0', 'pos')):
    curves[n] = [nb(cv[m].values, t) for t in TH]
res['curves'] = curves
# where the random forest beats flag-all and is above zero
rf = np.array(curves['rf']); al = np.array(curves['all'])
res['rf_beats_all_from'] = float(TH[np.argmax(rf > al + 1e-9)]) if (rf > al + 1e-9).any() else None
res['rf_positive_until'] = float(TH[np.where(rf > 1e-9)[0].max()]) if (rf > 1e-9).any() else None
# operating points: flag the top share of views by predicted abandonment hazard (random forest), and by position only
ops = {}
for m, n in (('M4', 'rf'), ('M0', 'pos')):
    p = cv[m].values
    for share in (0.05, 0.10, 0.20):
        t = np.quantile(p, 1 - share); f = p >= t
        comp = pd.Series(endclass[f]).value_counts(normalize=True).to_dict()
        ops[f'{n}_{int(share * 100)}'] = {'threshold': float(t), 'flagged_share': float(f.mean()), 'recall': float(y[f].sum() / y.sum()),
                                         'precision': float(y[f].mean()), 'lift': float(y[f].mean() / prev),
                                         'flagged_composition': comp,
                                         'first_view_share': float((d.k.values[f] == 1).mean())}
res['operating'] = ops
# sitting level: share of abandoned sittings whose last view (the abandoning view) is flagged at top 10% / 20%
json.dump(res, open(os.path.join(OUTD, 'decision.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'curves'}, indent=1))
