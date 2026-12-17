"""E7 (plan.md): why does the momentum gain vanish on the temporal split? Descriptive comparison of the temporal training
and test parts, adversarial validation, and the base vs momentum AUC on test learners seen / not seen in training and
by month. Writes output/temporal_shift_e7.json (aggregates only)."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
B = int(os.environ.get('NBOOT') or 1000)

d = load(); y = d.end.values
Xb, _ = design(d); S = sitting_table(d); ST = static_features(d, CLEAN)
tr, te, cut = temporal_split(d)
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
DRAFT, TUNED_T = TU['settings'][0], TU['temporal']['setting']
res = {'cut': str(cut), 'n_train_rows': int(len(tr)), 'n_test_rows': int(len(te))}


def share(col, rows):
    return {str(k): float(v) for k, v in d.iloc[rows][col].astype(str).value_counts(normalize=True).items()}


# ---- 1. composition of the two parts ----
seen_l = set(d.learner_id.values[tr]); seen_les = set(d.lesson.values[tr])
comp = {}
for name, rows in (('train', tr), ('test', te)):
    dd = d.iloc[rows]; ends = dd[dd.end == 1]
    comp[name] = {'end_rate': float(dd.end.mean()), 'mean_k': float(dd.k.mean()),
                  'median_sitting_views': float(dd.groupby('sitting').k.max().median()),
                  'first_sitting_share': float((dd.prior_sittings == 0).mean()), 'account_class': share('account_class', rows),
                  'lesson_type': share('lesson_type', rows), 'device': share('device', rows),
                  'end_types': {str(k): float(v) for k, v in ends.etype.value_counts(normalize=True).items()},
                  'n_learners': int(dd.learner_id.nunique()), 'n_lessons': int(dd.lesson.nunique())}
tdd = d.iloc[te]
comp['test_rows_learner_seen_share'] = float(tdd.learner_id.isin(seen_l).mean())
comp['test_rows_lesson_seen_share'] = float(tdd.lesson.isin(seen_les).mean())
comp['test_learners_new_share'] = float(1 - np.mean([l in seen_l for l in tdd.learner_id.unique()]))
res['composition'] = comp

# ---- 2. adversarial validation: can the display features tell the two periods apart? (clock columns removed) ----
period = np.zeros(len(d), int); period[te] = 1
keep = np.concatenate([tr, te])
Xa = Xb.drop(columns=[c for c in Xb.columns if c == 'hour' or c.startswith('weekday')])
pa = np.zeros(len(d))
for a, b in folds(d.iloc[keep].reset_index(drop=True)):
    ra, rb = keep[a], keep[b]
    m = HistGradientBoostingClassifier(**DRAFT, random_state=1, early_stopping=False).fit(Xa.values[ra], period[ra])
    pa[rb] = m.predict_proba(Xa.values[rb])[:, 1]
res['adversarial_auc'] = auc(period[keep], pa[keep])
Lk = d.learner_id.values[keep]; ul = np.unique(Lk); half_l = set(np.random.default_rng(SEED).choice(ul, len(ul) // 2, replace=False))
h1 = keep[np.isin(Lk, list(half_l))]; h2 = keep[~np.isin(Lk, list(half_l))]
m = HistGradientBoostingClassifier(**DRAFT, random_state=1, early_stopping=False).fit(Xa.values[h1], period[h1])
pi = permutation_importance(m, Xa.values[h2], period[h2], scoring='roc_auc', n_repeats=3, random_state=SEED, n_jobs=4)
top = np.argsort(-pi.importances_mean)[:8]
res['adversarial_top_features'] = {Xa.columns[i]: float(pi.importances_mean[i]) for i in top}


# ---- 3. base vs momentum (draft and tuned) on the test part, by seen / unseen learner and by month ----
def fit_pred(X, cfg):
    return np.mean([HistGradientBoostingClassifier(**cfg, random_state=s, early_stopping=False).fit(X[tr], y[tr])
                    .predict_proba(X[te])[:, 1] for s in (1, 2, 3)], axis=0)


Xm = pd.concat([Xb, pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]], axis=1).values
P = {'base': fit_pred(Xb.values, DRAFT), 'mom': fit_pred(Xm, DRAFT), 'mom_tuned': fit_pred(Xm, TUNED_T)}
yt = y[te]; seen = tdd.learner_id.isin(seen_l).values; month = tdd.ts.dt.strftime('%Y-%m').values
L = tdd.learner_id.unique(); IDX = tdd.reset_index(drop=True).groupby('learner_id').indices
rng = np.random.default_rng(SEED + 1)
BOOT = [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(p1, p0, m):
    a = []
    for rows in BOOT:
        rows = rows[m[rows]]
        if len(np.unique(yt[rows])) > 1: a.append(auc(yt[rows], p1[rows]) - auc(yt[rows], p0[rows]))
    return {'d': float(auc(yt[m], p1[m]) - auc(yt[m], p0[m])), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


groups = {'all': np.ones(len(te), bool), 'seen_learners': seen, 'new_learners': ~seen}
for mo in sorted(set(month)): groups[f'month_{mo}'] = month == mo
res['by_group'] = {}
for g, m in groups.items():
    if yt[m].sum() < 30: continue
    res['by_group'][g] = {'n_rows': int(m.sum()), 'n_ends': int(yt[m].sum()), **{f'auc_{k}': auc(yt[m], p[m]) for k, p in P.items()},
                          'mom_vs_base': diff(P['mom'], P['base'], m), 'mom_tuned_vs_base': diff(P['mom_tuned'], P['base'], m)}
json.dump(res, open(os.path.join(OUTD, 'temporal_shift_e7.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
