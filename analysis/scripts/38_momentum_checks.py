"""Robustness checks for the momentum family (plan.md E4; exploratory additions logged in NOTES.md):
 (1) matched views only: the E4 comparison refitted on views whose production round was found (the paper's matched-only
     sensitivity), because the stopping-point signals come from that join;
 (2) the full metric protocol for M3 with and without momentum: Brier, integrated Brier, calibration intercept and
     slope, horizon AUCs (end within 1, 3, 5 views).
Out-of-fold predictions are saved to WORK_DIR (row level, git-ignored); aggregates to output/momentum_checks.json."""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT') or 1000)
d = load(); y = d.end.values; fl = folds(d)
Xb, _ = design(d)
S = sitting_table(d)
ST = static_features(d, CLEAN)


def gb(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=seed, early_stopping=False)


def run(tr, te, mom):
    X = pd.concat([Xb, pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]], axis=1) if mom else Xb
    return np.mean([gb(s).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1] for s in (1, 2, 3)], axis=0)


def oof(mom, rows=None):
    """Out-of-fold predictions; with `rows`, training and testing are restricted to those rows (same learner folds)."""
    keep = np.ones(len(d), bool) if rows is None else rows
    jobs = [(tr[keep[tr]], te[keep[te]]) for tr, te in fl]
    R = Parallel(n_jobs=NJ)(delayed(run)(tr, te, mom) for tr, te in jobs)
    p = np.full(len(d), np.nan)
    for (_, te), r in zip(jobs, R): p[te] = r
    return p


rng = np.random.default_rng(SEED)
L = d.learner_id.unique(); IDX = d.groupby('learner_id').indices
BOOT = [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(p1, p0, m):
    a = []
    for rows in BOOT:
        rows = rows[m[rows]]
        if len(np.unique(y[rows])) > 1: a.append(auc(y[rows], p1[rows]) - auc(y[rows], p0[rows]))
    return {'d': float(auc(y[m], p1[m]) - auc(y[m], p0[m])), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


def metrics(p):
    ci_, cs = calib(y, p)
    out = {'auc': auc(y, p), 'brier': float(brier_score_loss(y, p)), 'ibs': ibs(d, p), 'cal_int': ci_, 'cal_slope': cs}
    for h in (1, 3, 5): out[f'auc_h{h}'] = auc(horizon_labels(d, h), p)
    return out


t0 = time.time(); res = {}
pb, pm = oof(False), oof(True)
pd.DataFrame({'row': np.arange(len(d)), 'sitting': d.sitting, 'learner_id': d.learner_id, 'k': d.k, 'y': y, 'M3': pb,
              'M3_mom': pm}).to_csv(os.path.join(DATA, f'pred_cv_end_{MODE}_mom.csv.gz'), index=False)
res['protocol'] = {'M3_base': metrics(pb), 'M3_mom': metrics(pm)}
for h in (3, 5):
    yh = horizon_labels(d, h); a = []
    for rows in BOOT:
        if len(np.unique(yh[rows])) > 1: a.append(auc(yh[rows], pm[rows]) - auc(yh[rows], pb[rows]))
    res['protocol'][f'diff_auc_h{h}'] = {'d': float(auc(yh, pm) - auc(yh, pb)), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}
print('protocol done', round(time.time() - t0), 's', flush=True)

m = d.matched.values == 1
qb, qm = oof(False, m), oof(True, m)
res['matched_only'] = {'n_rows': int(m.sum()), 'share_rows': float(m.mean()), 'auc_base': auc(y[m], qb[m]), 'auc_mom': auc(y[m], qm[m]),
                       'diff': diff(np.nan_to_num(qm), np.nan_to_num(qb), m)}
res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(os.path.join(OUTD, 'momentum_checks.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
