"""E6 (plan.md): hyperparameter tuning of M3 (display set + momentum) with nested learner-grouped cross-validation.
Outer: the usual 5 learner folds. Inner: 3 learner folds inside each outer training set, with the fold-fitted momentum
features refitted on each inner training part. 40 random settings + the draft setting. The best inner setting is refitted
on the outer training set (seeds 1-3) and scored on the outer test fold. Same search on the temporal split.
Writes output/tuning_e6.json (aggregates only)."""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
NJ = int(os.environ.get('NJOBS', 7)); B = int(os.environ.get('NBOOT') or 1000); NCFG = 40

d = load(); y = d.end.values; fl = folds(d); groups = d.learner_id.values
Xb, _ = design(d); S = sitting_table(d); ST = static_features(d, CLEAN)
DRAFT = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, max_features=1.0)
GRID = dict(learning_rate=[.02, .03, .05, .08, .1], max_iter=[150, 300, 500, 800], max_leaf_nodes=[7, 10, 15, 23, 31],
            min_samples_leaf=[20, 40, 80, 160], l2_regularization=[0, .3, 1, 3, 10], max_features=[.5, .75, 1.0])
rng = np.random.default_rng(SEED)
CFGS = [DRAFT] + [{k: v[rng.integers(len(v))] for k, v in GRID.items()} for _ in range(NCFG)]
CFGS = [{k: (float(v) if isinstance(v, float) else int(v)) for k, v in c.items()} for c in CFGS]


def X_for(tr):
    """Display set + momentum, with fold-fitted statistics learned on rows `tr` only."""
    return pd.concat([Xb, pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]], axis=1).values


def fit_pred(X, tr, te, cfg, seeds=(1,)):
    return np.mean([HistGradientBoostingClassifier(**cfg, random_state=s, early_stopping=False).fit(X[tr], y[tr])
                    .predict_proba(X[te])[:, 1] for s in seeds], axis=0)


def inner_splits(tr):
    g = GroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    return [(tr[a], tr[b]) for a, b in g.split(tr, y[tr], groups=groups[tr])]


def search(tr):
    """Inner AUC of every setting; returns (best index, inner AUC per setting)."""
    inn = inner_splits(tr); Xs = [X_for(a) for a, _ in inn]
    jobs = [(c, i) for c in range(len(CFGS)) for i in range(len(inn))]
    P = Parallel(n_jobs=NJ)(delayed(fit_pred)(Xs[i], inn[i][0], inn[i][1], CFGS[c]) for c, i in jobs)
    sc = np.zeros((len(CFGS), len(inn)))
    for (c, i), p in zip(jobs, P): sc[c, i] = auc(y[inn[i][1]], p)
    m = sc.mean(1); return int(np.argmax(m)), m


def outer(tr, te):
    best, m = search(tr); X = X_for(tr)
    pt, pdft = Parallel(n_jobs=2)(delayed(fit_pred)(X, tr, te, c, (1, 2, 3)) for c in (CFGS[best], DRAFT))
    return {'best': best, 'inner_auc_best': float(m[best]), 'inner_auc_draft': float(m[0]), 'p_tuned': pt, 'p_draft': pdft}


t0 = time.time(); res = {'settings': CFGS, 'folds': []}
pt = np.zeros(len(d)); p0 = np.zeros(len(d))
for f, (tr, te) in enumerate(fl):
    r = outer(tr, te); pt[te] = r['p_tuned']; p0[te] = r['p_draft']
    res['folds'].append({'fold': f, 'best': r['best'], 'setting': CFGS[r['best']], 'inner_auc_best': r['inner_auc_best'],
                         'inner_auc_draft': r['inner_auc_draft'], 'outer_auc_tuned': auc(y[te], r['p_tuned']),
                         'outer_auc_draft': auc(y[te], r['p_draft'])})
    print('fold', f, res['folds'][-1], round(time.time() - t0), 's', flush=True)

L = d.learner_id.unique(); IDX = d.groupby('learner_id').indices
rng = np.random.default_rng(SEED + 1)                        # bootstrap draws independent of the setting draws
BOOT = [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(p1, p0, m):
    a = []
    for rows in BOOT:
        rows = rows[m[rows]]
        if len(np.unique(y[rows])) > 1: a.append(auc(y[rows], p1[rows]) - auc(y[rows], p0[rows]))
    return {'d': float(auc(y[m], p1[m]) - auc(y[m], p0[m])), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


allm = np.ones(len(d), bool)
res['cv'] = {'auc_tuned': auc(y, pt), 'auc_draft': auc(y, p0), 'diff': diff(pt, p0, allm)}

tr, te, cut = temporal_split(d)
r = outer(tr, te); q1 = np.zeros(len(d)); q0 = np.zeros(len(d)); q1[te] = r['p_tuned']; q0[te] = r['p_draft']
tm = np.zeros(len(d), bool); tm[te] = True
res['temporal'] = {'best': r['best'], 'setting': CFGS[r['best']], 'inner_auc_best': r['inner_auc_best'],
                   'inner_auc_draft': r['inner_auc_draft'], 'auc_tuned': auc(y[te], r['p_tuned']),
                   'auc_draft': auc(y[te], r['p_draft']), 'diff': diff(q1, q0, tm)}
res['optimism_mean'] = float(np.mean([f['inner_auc_best'] - f['outer_auc_tuned'] for f in res['folds']]))
res['n_distinct_best'] = len({f['best'] for f in res['folds']})
res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(os.path.join(OUTD, 'tuning_e6.json'), 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('cv', 'temporal', 'optimism_mean', 'n_distinct_best', 'runtime_s')}, indent=1))
