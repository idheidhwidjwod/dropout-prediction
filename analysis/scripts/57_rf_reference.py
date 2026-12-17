"""E20 (plan.md): the final P3 model against the strongest baseline, M4 (random forest), as well as M3.

Same rows, folds, per-fold tuned settings (E6) and learner bootstrap as E8 (44_final.py); the baselines are the cached
out-of-fold predictions of the paper pipeline. Writes output/rf_reference_e20.json (aggregates only)."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT') or 1000)
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))


def fit_pred(d, y, Xb, S, ST, tr, te, cfg):
    """Final model (as 44_final.py): paper features + P3 signals, GB with the given setting, mean of three seeds."""
    X = pd.concat([Xb, pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]], axis=1).values
    return np.mean([HistGradientBoostingClassifier(**cfg, random_state=s, early_stopping=False).fit(X[tr], y[tr])
                    .predict_proba(X[te])[:, 1] for s in (1, 2, 3)], axis=0)


def boot_sets(d, rows=None):
    dd = d if rows is None else d.iloc[rows].reset_index(drop=True)
    L = dd.learner_id.unique(); IDX = dd.groupby('learner_id').indices; rng = np.random.default_rng(SEED + 1)
    return [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(y, p1, p0, BOOT):
    a = [auc(y[r], p1[r]) - auc(y[r], p0[r]) for r in BOOT if len(np.unique(y[r])) > 1]
    return {'d': float(auc(y, p1) - auc(y, p0)), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


d = load(); y = d.end.values; fl = folds(d)
Xb, S, ST = design(d)[0], sitting_table(d), static_features(d, CLEAN)
cv = pd.read_csv(os.path.join(DATA, 'pred_cv_end_display.csv.gz')); assert (cv.y.values == y).all()
R = Parallel(n_jobs=NJ)(delayed(fit_pred)(d, y, Xb, S, ST, tr, te, TU['settings'][TU['folds'][f]['best']])
                        for f, (tr, te) in enumerate(fl))
pe = np.zeros(len(d))
for (_, te), r in zip(fl, R): pe[te] = r
BOOT = boot_sets(d)
res = {'cv': {'auc_final': auc(y, pe), 'auc_M3': auc(y, cv.M3.values), 'auc_M4': auc(y, cv.M4.values),
              'final_vs_M3': diff(y, pe, cv.M3.values, BOOT), 'final_vs_M4': diff(y, pe, cv.M4.values, BOOT),
              'M4_vs_M3': diff(y, cv.M4.values, cv.M3.values, BOOT)}}
tp = pd.read_csv(os.path.join(DATA, 'pred_temporal_end_display.csv.gz'))
tr, te, _ = temporal_split(d); assert (tp.row.values == te).all()
pt = fit_pred(d, y, Xb, S, ST, tr, te, TU['temporal']['setting']); yt = y[te]; BT = boot_sets(d, te)
res['temporal'] = {'auc_final': auc(yt, pt), 'auc_M3': auc(yt, tp.M3.values), 'auc_M4': auc(yt, tp.M4.values),
                   'final_vs_M3': diff(yt, pt, tp.M3.values, BT), 'final_vs_M4': diff(yt, pt, tp.M4.values, BT)}
json.dump(res, open(os.path.join(OUTD, 'rf_reference_e20.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
