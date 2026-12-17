"""RQ1 evaluation: AUC (overall, per horizon, early/late), Brier, IBS, log loss, calibration; learner-cluster bootstrap."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
B = int(os.environ.get('NBOOT', 1000))
TARGET = os.environ.get('TARGET', 'end')
d = load()
if TARGET != 'end':
    d = d[d.etype != 'censored'].reset_index(drop=True)
    d['end'] = ((d.end == 1) & (d.etype == {'abandon': 'abandoned', 'pause': 'paused'}[TARGET])).astype(int)
cv = pd.read_csv(os.path.join(DATA, f'pred_cv_{TARGET}_{MODE}.csv.gz'))
M = [m for m in ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'] if m in cv]
res = {}

def metrics(df, dd):
    r = {}
    for m in M:
        p = np.clip(df[m].values, 1e-6, 1 - 1e-6); y = df.y.values
        ci, cs = calib(y, p)
        r[m] = {'auc': auc(y, p), 'brier': brier_score_loss(y, p), 'logloss': log_loss(y, p), 'ibs': ibs(dd, p),
                'cal_int': ci, 'cal_slope': cs, 'mean_p': float(p.mean()), 'base': float(y.mean())}
        for h in (1, 3, 5):
            r[m][f'auc_h{h}'] = auc(horizon_labels(dd, h), p)
        e = dd.k.values <= 3
        r[m]['auc_early'] = auc(y[e], p[e]); r[m]['auc_late'] = auc(y[~e], p[~e])
    return r

def boot(df, B=B, seed=SEED):
    rng = np.random.default_rng(seed)
    L = df.learner_id.unique(); idx = df.groupby('learner_id').indices
    A = {m: [] for m in M}
    for b in range(B):
        s = rng.choice(L, len(L), replace=True)
        rows = np.concatenate([idx[l] for l in s]); y = df.y.values[rows]
        for m in M: A[m].append(roc_auc_score(y, df[m].values[rows]))
    A = {m: np.array(v) for m, v in A.items()}
    out = {}
    for m in M:
        out[m] = {'auc_lo': float(np.percentile(A[m], 2.5)), 'auc_hi': float(np.percentile(A[m], 97.5))}
        for ref in [r for r in ('M0', 'M1', 'M3') if r in M]:
            if m == ref: continue
            dlt = A[m] - A[ref]
            out[m][f'd_{ref}'] = float(np.mean(dlt)); out[m][f'd_{ref}_lo'] = float(np.percentile(dlt, 2.5))
            out[m][f'd_{ref}_hi'] = float(np.percentile(dlt, 97.5)); out[m][f'd_{ref}_p'] = float(2 * min((dlt <= 0).mean(), (dlt >= 0).mean()))
    return out

assert len(cv) == len(d) and (cv.y.values == d.end.values).all()
res['cv'] = metrics(cv, d); bcv = boot(cv)
for m in M: res['cv'][m].update(bcv[m])
# per-fold AUC spread
res['cv_fold_auc'] = {m: [auc(g.y, g[m]) for _, g in cv.groupby('fold')] for m in M}
if TARGET != 'end':
    json.dump(res, open(os.path.join(OUTD, f'eval_{TARGET}_{MODE}.json'), 'w'), indent=1); print(pd.DataFrame(res['cv']).T[['auc', 'auc_lo', 'auc_hi', 'auc_early', 'auc_late', 'brier']].round(3)); sys.exit()
tp = pd.read_csv(os.path.join(DATA, f'pred_temporal_end_{MODE}.csv.gz'))
dt = d.iloc[tp.row.values].reset_index(drop=True)
res['temporal'] = metrics(tp, dt); bt = boot(tp)
for m in M: res['temporal'][m].update(bt[m])
u = tp.seen_learner.values == False
res['temporal_unseen'] = metrics(tp[u].reset_index(drop=True), dt[u].reset_index(drop=True))
res['temporal_unseen_n_rows'] = int(u.sum()); res['temporal_unseen_n_learners'] = int(tp[u].learner_id.nunique())
# reliability curve data (deciles) for M1, M3, M5
rel = {}
for m in [x for x in ['M0', 'M1', 'M3', 'M5'] if x in M]:
    q = pd.qcut(cv[m], 10, duplicates='drop')
    g = cv.groupby(q, observed=True).agg(p=(m, 'mean'), o=('y', 'mean'), n=('y', 'size'))
    rel[m] = g.to_dict('list')
res['reliability'] = rel
# hazard by view number (observed and mean predicted)
res['hazard_by_k'] = cv.assign(kk=cv.k.clip(upper=20)).groupby('kk').agg(obs=('y', 'mean'), n=('y', 'size'), M3=('M3', 'mean'), M5=('M5', 'mean'), M1=('M1', 'mean')).reset_index().to_dict('list')
json.dump(res, open(os.path.join(OUTD, f'eval_rq1_{MODE}.json'), 'w'), indent=1)
for k in ('cv', 'temporal', 'temporal_unseen'):
    print(k); print(pd.DataFrame(res[k]).T[['auc', 'auc_h1', 'auc_h3', 'auc_h5', 'auc_early', 'auc_late', 'brier', 'ibs', 'cal_int', 'cal_slope'] + (['auc_lo', 'auc_hi', 'd_M1', 'd_M1_lo', 'd_M1_hi'] if k != 'temporal_unseen' else [])].round(3))
