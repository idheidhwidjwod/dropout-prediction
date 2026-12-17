"""E12 final step (plan.md): evaluate ONCE on the lockbox learners.
The candidate with the highest development AUC in output/explore_e12.json is refitted on all development learners and
scored on the lockbox, together with the paper M3 (c00) and the E4 momentum M3 (c01) refitted the same way.
Paired learner-bootstrap CIs on the lockbox. Refuses to run if output/lockbox_e12.json already exists.
Not part of run.sh. Writes output/lockbox_e12.json (aggregates only)."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from lockbox import lockbox_mask
from explore_feats import gap_features, dropoff_features
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import rankdata
B = int(os.environ.get('NBOOT') or 1000)
OUT = os.path.join(OUTD, 'lockbox_e12.json')
if os.path.exists(OUT): sys.exit('lockbox already evaluated: ' + OUT)

EX = json.load(open(os.path.join(OUTD, 'explore_e12.json')))
cands = {k: v for k, v in EX.items() if not k.startswith('_')}
chosen = max(cands, key=lambda k: cands[k]['dev_auc'])
d = load(); y = d.end.values; lock = lockbox_mask(d)
tr, te = np.where(~lock)[0], np.where(lock)[0]
Xb, _ = design(d); S = sitting_table(d); ST = static_features(d, CLEAN)
S['lesson'] = d.groupby('sitting').lesson.first()
GAP = gap_features(d, S); TXT = d[FAMILIES['content_text']].astype(float).fillna(-1)
I = EX['_info']; TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
SLOW = dict(learning_rate=0.01, max_iter=1000, max_leaf_nodes=10, min_samples_leaf=40, l2_regularization=10.0, max_features=0.5)   # E12 round 2
CFG = {'draft': TU['settings'][0], 'tuned': I['tuned'], 'tuned_b': I['tuned_b'], 'slow': SLOW}


def X_for(fs):
    parts = [Xb]
    if 'mom' in fs: parts.append(pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM])
    if 'gap' in fs: parts.append(GAP)
    if 'drop' in fs: parts.append(dropoff_features(d, y, tr, SEED))
    if 'txt' in fs: parts.append(TXT)
    return pd.concat(parts, axis=1).values


def model(kind, seed):
    kind = kind.replace('_1s', '')
    if kind in CFG: return HistGradientBoostingClassifier(**CFG[kind], random_state=seed, early_stopping=False)
    if kind == 'rf': return RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features='sqrt', n_jobs=4, random_state=seed)
    if kind == 'rf_deep': return RandomForestClassifier(n_estimators=500, min_samples_leaf=10, max_features=0.3, n_jobs=4, random_state=seed)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def predict(name):
    spec = cands[name]['spec']
    if isinstance(spec[0], list) and len(spec) == 2 and isinstance(spec[1], str):      # (feature sets, model kind)
        fs, kind = spec; X = X_for(fs); seeds = (1,) if kind == 'logit' or kind.endswith('_1s') else (1, 2, 3)
        return np.mean([model(kind, s).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in seeds], axis=0)
    return np.mean([rankdata(predict(c)) / len(te) for c in spec], axis=0)               # blend of candidates


P = {n: predict(n) for n in dict.fromkeys(['c00_paper', 'c01_mom', chosen])}
yl = y[te]; dl = d.iloc[te].reset_index(drop=True)
L = dl.learner_id.unique(); IDX = dl.groupby('learner_id').indices; rng = np.random.default_rng(SEED + 2)
BOOT = [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def ci_auc(p):
    a = [auc(yl[r], p[r]) for r in BOOT if len(np.unique(yl[r])) > 1]
    return [auc(yl, p), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def diff(p1, p0):
    a = [auc(yl[r], p1[r]) - auc(yl[r], p0[r]) for r in BOOT if len(np.unique(yl[r])) > 1]
    return {'d': float(auc(yl, p1) - auc(yl, p0)), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


res = {'chosen': chosen, 'chosen_dev_auc': cands[chosen]['dev_auc'], 'n_candidates_tried': len(cands),
       'n_lock_rows': int(len(te)), 'n_lock_learners': int(len(L)), 'n_lock_ends': int(yl.sum()),
       'auc': {n: ci_auc(p) for n, p in P.items()},
       'diff_chosen_vs_paper': diff(P[chosen], P['c00_paper']), 'diff_chosen_vs_mom': diff(P[chosen], P['c01_mom'])}
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps(res, indent=1))
