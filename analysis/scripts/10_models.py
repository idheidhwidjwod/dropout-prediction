"""RQ1: fit the tabular hazard models under learner-grouped CV and the temporal split; save predictions."""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import statsmodels.api as sm
warnings.filterwarnings('ignore')
TAG = os.environ.get('TAG', '')
TARGET = os.environ.get('TARGET', 'end')   # end | abandon | pause
d = load(TAG)
if TARGET != 'end':
    # cause-specific hazards: drop sittings with a censored end type; event = end of the given type
    d = d[d.etype != 'censored'].reset_index(drop=True)
    want = {'abandon': 'abandoned', 'pause': 'paused', 'complete': 'completed'}[TARGET]
    d['end'] = ((d.end == 1) & (d.etype == want)).astype(int)
X, fmap = design(d)
y = d.end.values
KCAP = 30

def m0(tr, te):  # position-only life table
    k = d.k.clip(upper=KCAP)
    h = pd.Series(y[tr]).groupby(k.values[tr]).mean()
    return k.iloc[te].map(h).fillna(y[tr].mean()).values

def m1(tr, te):
    sc = StandardScaler().fit(X.iloc[tr])
    Kd = pd.get_dummies(d.k.clip(upper=12).astype(int), prefix='kb', dtype=float).values
    Xt = np.hstack([sc.transform(X.iloc[tr]), Kd[tr]]); Xe = np.hstack([sc.transform(X.iloc[te]), Kd[te]])
    m = LogisticRegression(C=0.5, max_iter=3000).fit(Xt, y[tr])
    return m.predict_proba(Xe)[:, 1]

def m2(tr, te):  # grouped-time PH: cloglog with position strata
    sc = StandardScaler().fit(X.iloc[tr])
    Kd = pd.get_dummies(d.k.clip(upper=12).astype(int), prefix='kb', dtype=float).values
    keep = X.iloc[tr].std().values > 0
    Xt = np.hstack([Kd[tr], sc.transform(X.iloc[tr])[:, keep]]); Xe = np.hstack([Kd[te], sc.transform(X.iloc[te])[:, keep]])
    fam = sm.families.Binomial(link=sm.families.links.CLogLog())
    res = sm.GLM(y[tr], Xt, family=fam).fit_regularized(alpha=1e-3, L1_wt=0.0, maxiter=300)
    eta = Xe @ res.params
    return 1 - np.exp(-np.exp(np.clip(eta, -30, 5)))

def m3(tr, te, seeds=(1, 2, 3)):
    ps = []
    for s in seeds:
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=s, early_stopping=False)
        m.fit(X.iloc[tr], y[tr]); ps.append(m.predict_proba(X.iloc[te])[:, 1])
    return np.mean(ps, axis=0)

def m4(tr, te, seeds=(1, 2, 3)):
    ps = []
    for s in seeds:
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features='sqrt', n_jobs=1, random_state=s)
        m.fit(X.iloc[tr], y[tr]); ps.append(m.predict_proba(X.iloc[te])[:, 1])
    return np.mean(ps, axis=0)

MODELS = {'M0': m0, 'M1': m1, 'M2': m2, 'M3': m3, 'M4': m4}
out = pd.DataFrame({'row': np.arange(len(d)), 'sitting': d.sitting, 'learner_id': d.learner_id, 'k': d.k, 'y': y})
fl = folds(d)
for name, fn in MODELS.items():
    t = time.time(); p = np.full(len(d), np.nan); fid = np.zeros(len(d), int)
    from joblib import Parallel, delayed
    R = Parallel(n_jobs=int(os.environ.get('NJOBS', 5)))(delayed(fn)(tr, te) for tr, te in fl)
    for i, ((tr, te), pp) in enumerate(zip(fl, R)):
        p[te] = pp; fid[te] = i
    out[name] = p; out['fold'] = fid
    print(name, 'cv done', round(time.time() - t, 1), 's', round(auc(y, p), 3), flush=True)
out.to_csv(os.path.join(DATA, f'pred_cv_{TARGET}_{MODE}{TAG}.csv.gz'), index=False)
if TARGET == 'end' and not TAG:
    tr, te, cut = temporal_split(d)
    tout = pd.DataFrame({'row': te, 'sitting': d.sitting.values[te], 'learner_id': d.learner_id.values[te], 'k': d.k.values[te], 'y': y[te]})
    tout['seen_learner'] = d.learner_id.values[te]
    seen = set(d.learner_id.values[tr]); tout['seen_learner'] = [l in seen for l in tout.seen_learner]
    for name, fn in MODELS.items():
        tout[name] = fn(tr, te); print(name, 'temporal', round(auc(tout.y, tout[name]), 3), flush=True)
    tout.to_csv(os.path.join(DATA, f'pred_temporal_end_{MODE}.csv.gz'), index=False)
    json.dump({'cut': str(cut), 'n_train_rows': int(len(tr)), 'n_test_rows': int(len(te)),
               'n_train_sittings': int(d.sitting.values[tr].size and pd.Series(d.sitting.values[tr]).nunique()),
               'n_test_sittings': int(pd.Series(d.sitting.values[te]).nunique()),
               'n_test_learners': int(pd.Series(d.learner_id.values[te]).nunique()),
               'n_test_learners_unseen': int(len(set(d.learner_id.values[te]) - seen)),
               'n_features': int(X.shape[1])},
              open(os.path.join(OUTD, f'temporal_split_{MODE}.json'), 'w'), indent=1)
