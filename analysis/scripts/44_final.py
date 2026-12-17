"""E8, E9, E11 (plan.md).
 E8: paper M3 (cached) vs M3 + momentum with the per-fold settings chosen by E6, CV and temporal split.
 E9: abandonment target, top 5/10/20% of views flagged: share of abandonment views caught, improved model vs paper M3/M4.
 E11: AUC by subgroup (account class, first vs returning sitting, lesson type, device) for paper M3 and the E8 model.
Writes output/final_e8_e9_e11.json (aggregates only)."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT') or 1000)
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
picks = [f['best'] for f in TU['folds']]; TUNED = TU['settings'][max(set(picks), key=picks.count)]


def setup(d):
    return design(d)[0], sitting_table(d), static_features(d, CLEAN)


def fit_pred(d, y, Xb, S, ST, tr, te, cfg):
    X = pd.concat([Xb, pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]], axis=1).values
    return np.mean([HistGradientBoostingClassifier(**cfg, random_state=s, early_stopping=False).fit(X[tr], y[tr])
                    .predict_proba(X[te])[:, 1] for s in (1, 2, 3)], axis=0)


def boot_sets(d, rows=None):
    dd = d if rows is None else d.iloc[rows].reset_index(drop=True)
    L = dd.learner_id.unique(); IDX = dd.groupby('learner_id').indices; rng = np.random.default_rng(SEED + 1)
    return [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(y, p1, p0, BOOT, m=None):
    m = np.ones(len(y), bool) if m is None else m; a = []
    for rows in BOOT:
        rows = rows[m[rows]]
        if len(np.unique(y[rows])) > 1: a.append(auc(y[rows], p1[rows]) - auc(y[rows], p0[rows]))
    return {'d': float(auc(y[m], p1[m]) - auc(y[m], p0[m])), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


res = {}
# ---------------- E8 ----------------
d = load(); y = d.end.values; fl = folds(d); Xb, S, ST = setup(d)
cv = pd.read_csv(os.path.join(DATA, 'pred_cv_end_display.csv.gz')); assert (cv.y.values == y).all()
R = Parallel(n_jobs=NJ)(delayed(fit_pred)(d, y, Xb, S, ST, tr, te, TU['settings'][TU['folds'][f]['best']]) for f, (tr, te) in enumerate(fl))
pe = np.zeros(len(d))
for (_, te), r in zip(fl, R): pe[te] = r
BOOT = boot_sets(d)
res['E8'] = {'cv': {'auc_paper_M3': auc(y, cv.M3.values), 'auc_improved': auc(y, pe), 'diff': diff(y, pe, cv.M3.values, BOOT)}}
tp = pd.read_csv(os.path.join(DATA, 'pred_temporal_end_display.csv.gz'))
tr, te, _ = temporal_split(d); assert (tp.row.values == te).all()
pt = fit_pred(d, y, Xb, S, ST, tr, te, TU['temporal']['setting']); yt = y[te]
res['E8']['temporal'] = {'auc_paper_M3': auc(yt, tp.M3.values), 'auc_improved': auc(yt, pt),
                         'diff': diff(yt, pt, tp.M3.values, boot_sets(d, te))}
print('E8', json.dumps(res['E8']), flush=True)

# ---------------- E11 ----------------
G = {'account_class': d.account_class.astype(str).values, 'sitting': np.where(d.prior_sittings.values == 0, 'first', 'returning'),
     'lesson_type': d.lesson_type.astype(str).values, 'device': d.device.astype(str).values}
res['E11'] = {}
for g, v in G.items():
    for lev in sorted(set(v)):
        m = v == lev
        if y[m].sum() < 50 or y[m].sum() == m.sum(): continue
        a0, a1 = [], []
        for rows in BOOT:
            rows = rows[m[rows]]
            if len(np.unique(y[rows])) > 1: a0.append(auc(y[rows], cv.M3.values[rows])); a1.append(auc(y[rows], pe[rows]))
        res['E11'][f'{g}={lev}'] = {'n_rows': int(m.sum()), 'n_ends': int(y[m].sum()),
                                    'paper_M3': [auc(y[m], cv.M3.values[m]), float(np.percentile(a0, 2.5)), float(np.percentile(a0, 97.5))],
                                    'improved': [auc(y[m], pe[m]), float(np.percentile(a1, 2.5)), float(np.percentile(a1, 97.5))]}
print('E11 done', flush=True)

# ---------------- E9 ----------------
d = d[d.etype != 'censored'].reset_index(drop=True)
ya = ((d.end == 1) & (d.etype == 'abandoned')).astype(int).values
ab = pd.read_csv(os.path.join(DATA, 'pred_cv_abandon_display.csv.gz')); assert (ab.y.values == ya).all()
fl = folds(d); Xb, S, ST = setup(d)
R = Parallel(n_jobs=NJ)(delayed(fit_pred)(d, ya, Xb, S, ST, tr, te, TUNED) for tr, te in fl)
pa = np.zeros(len(d))
for (_, te), r in zip(fl, R): pa[te] = r
BA = boot_sets(d)


def caught(p, share, rows=None):
    rows = np.arange(len(p)) if rows is None else rows
    pp, yy = p[rows], ya[rows]; n = max(1, int(round(share * len(rows))))
    top = np.argsort(-pp, kind='stable')[:n]
    return float(yy[top].sum() / max(1, yy.sum())), float(yy[top].mean())


res['E9'] = {'n_views': int(len(d)), 'n_abandon_views': int(ya.sum()),
             'auc': {'paper_M3': auc(ya, ab.M3.values), 'paper_M4': auc(ya, ab.M4.values), 'improved': auc(ya, pa)}, 'top': {}}
for share in (0.05, 0.10, 0.20):
    row = {}
    for name, p in (('paper_M3', ab.M3.values), ('paper_M4', ab.M4.values), ('improved', pa)):
        c, prec = caught(p, share); row[name] = {'caught': c, 'precision': prec}
    for ref in ('paper_M3', 'paper_M4'):
        dd = [caught(pa, share, r)[0] - caught(ab[ref.replace('paper_', '')].values, share, r)[0] for r in BA]
        row[f'improved_minus_{ref}'] = {'d': row['improved']['caught'] - row[ref]['caught'],
                                        'lo': float(np.percentile(dd, 2.5)), 'hi': float(np.percentile(dd, 97.5))}
    res['E9']['top'][f'{int(share * 100)}pct'] = row
json.dump(res, open(os.path.join(OUTD, 'final_e8_e9_e11.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
