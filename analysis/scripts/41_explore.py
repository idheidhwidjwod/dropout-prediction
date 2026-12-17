"""E12 (plan.md): free search for a better display-time model on DEVELOPMENT learners only (lockbox excluded).
Every candidate tried is logged with its development out-of-fold AUC (5-fold learner CV on development learners) in
output/explore_e12.json, so the search is visible. Usage: python 41_explore.py [candidate ...] (default: all)."""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from lockbox import lockbox_mask
from explore_feats import gap_features, dropoff_features
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import rankdata

NJ = int(os.environ.get('NJOBS', 5))
d0 = load(); lock = lockbox_mask(d0)
d = d0[~lock].reset_index(drop=True); del d0
y = d.end.values; fl = folds(d)
Xb, _ = design(d); S = sitting_table(d); ST = static_features(d, CLEAN)
S['lesson'] = d.groupby('sitting').lesson.first()
GAP = gap_features(d, S)
TXT = d[FAMILIES['content_text']].astype(float).fillna(-1)
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
DRAFT = TU['settings'][0]
picks = [f['best'] for f in TU['folds']]
TUNED = TU['settings'][max(set(picks), key=picks.count)]          # setting chosen most often in E6
TUNED_B = TU['settings'][min(set(picks), key=picks.count)]
SLOW = dict(learning_rate=0.01, max_iter=1000, max_leaf_nodes=10, min_samples_leaf=40, l2_regularization=10.0, max_features=0.5)   # E12 round 2


def X_for(tr, fs):
    parts = [Xb]
    if 'mom' in fs: parts.append(pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM])
    if 'gap' in fs: parts.append(GAP)
    if 'drop' in fs: parts.append(dropoff_features(d, y, tr, SEED))
    if 'txt' in fs: parts.append(TXT)
    return pd.concat(parts, axis=1).values


def model(kind, seed):
    kind = kind.replace('_1s', '')
    if kind in ('draft', 'tuned', 'tuned_b', 'slow'):
        cfg = {'draft': DRAFT, 'tuned': TUNED, 'tuned_b': TUNED_B, 'slow': SLOW}[kind]
        return HistGradientBoostingClassifier(**cfg, random_state=seed, early_stopping=False)
    if kind == 'rf':
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features='sqrt', n_jobs=1, random_state=seed)
    if kind == 'rf_deep':
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=10, max_features=0.3, n_jobs=1, random_state=seed)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def run(tr, te, fs, kind):
    X = X_for(tr, fs); seeds = (1,) if kind == 'logit' or kind.endswith('_1s') else (1, 2, 3)
    return np.mean([model(kind, s).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in seeds], axis=0)


def oof(fs, kind):
    R = Parallel(n_jobs=NJ)(delayed(run)(tr, te, fs, kind) for tr, te in fl)
    p = np.zeros(len(d))
    for (_, te), r in zip(fl, R): p[te] = r
    return p


def rank_mean(*ps):
    """Average of within-fold ranks (scale-free blend; AUC only depends on order within the pooled set)."""
    out = np.zeros(len(d))
    for _, te in fl: out[te] = np.mean([rankdata(p[te]) / len(te) for p in ps], axis=0)
    return out


CAND = {
    'c00_paper':            (('',), 'draft'),
    'c01_mom':              (('mom',), 'draft'),
    'c02_mom_tuned':        (('mom',), 'tuned'),
    'c02s_mom_tuned_1seed': (('mom',), 'tuned_1s'),            # E6 check: tuned settings without the 3-seed average
    'c03_mom_gap':          (('mom', 'gap'), 'tuned'),
    'c04_mom_drop':         (('mom', 'drop'), 'tuned'),
    'c05_mom_txt':          (('mom', 'txt'), 'tuned'),
    'c06_all':              (('mom', 'gap', 'drop', 'txt'), 'tuned'),
    'c07_all_tuned_b':      (('mom', 'gap', 'drop', 'txt'), 'tuned_b'),
    'c08_all_rf':           (('mom', 'gap', 'drop', 'txt'), 'rf'),
    'c09_all_rf_deep':      (('mom', 'gap', 'drop', 'txt'), 'rf_deep'),
    'c10_all_logit':        (('mom', 'gap', 'drop', 'txt'), 'logit'),
    # round 2 (24 Nov, after round 1): around the best round-1 feature set
    'c11_mom_txt_rf':       (('mom', 'txt'), 'rf'),
    'c12_mom_txt_slow':     (('mom', 'txt'), 'slow'),
    'c13_mom_gap_txt':      (('mom', 'gap', 'txt'), 'tuned'),
}
BLENDS = {'b01_gb_rf': ('c06_all', 'c08_all_rf'), 'b02_gb_rf_logit': ('c06_all', 'c08_all_rf', 'c10_all_logit'),
          'b03_gb_gbB_rf': ('c06_all', 'c07_all_tuned_b', 'c08_all_rf'), 'b04_txt_gb_rf': ('c05_mom_txt', 'c11_mom_txt_rf')}

want = sys.argv[1:] or list(CAND) + list(BLENDS)
LOG = os.path.join(OUTD, 'explore_e12.json')
res = json.load(open(LOG)) if os.path.exists(LOG) else {}
res['_info'] = {'n_dev_rows': int(len(d)), 'n_dev_learners': int(d.learner_id.nunique()), 'n_dev_ends': int(y.sum()),
                'tuned': TUNED, 'tuned_b': TUNED_B}
P = {}
t0 = time.time()
for name in want:
    if name in CAND:
        fs, kind = CAND[name]; P[name] = oof(fs, kind)
    elif name in BLENDS:
        for c in BLENDS[name]:
            if c not in P: P[c] = oof(*CAND[c])
        P[name] = rank_mean(*[P[c] for c in BLENDS[name]])
    else:
        continue
    fa = [auc(y[te], P[name][te]) for _, te in fl]
    res[name] = {'dev_auc': auc(y, P[name]), 'fold_auc_mean': float(np.mean(fa)), 'fold_auc_sd': float(np.std(fa)),
                 'spec': CAND.get(name, BLENDS.get(name))}
    print(f"{name:20s} dev AUC {res[name]['dev_auc']:.4f}  folds {np.mean(fa):.4f} +- {np.std(fa):.4f}  ({round(time.time() - t0)} s)", flush=True)
    json.dump(res, open(LOG, 'w'), indent=1, default=str)
