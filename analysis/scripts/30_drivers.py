"""RQ2: feature-family permutation importance (overall, early, late), family ablations, SHAP directions,
matched-content sensitivity. Model: M3 (gradient-boosted hazard), one seed per fit."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
NJ = int(os.environ.get('NJOBS', 5))
d = load(); X, fmap = design(d); y = d.end.values
fams = fams_for()
def gb(seed=1):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=seed, early_stopping=False)
fl = folds(d)
early = d.k.values <= 3

def perm_fold(i, tr, te):
    m = gb().fit(X.iloc[tr], y[tr]); Xe = X.iloc[te].copy(); base = m.predict_proba(Xe)[:, 1]
    rng = np.random.default_rng(SEED + i); out = []
    for f in fams:
        cols = [c for c in X.columns if fmap[c] == f]
        for rep in range(5):
            Xp = Xe.copy(); perm = rng.permutation(len(Xe)); Xp[cols] = Xe[cols].values[perm]
            p = m.predict_proba(Xp)[:, 1]
            for sub, msk in (('all', np.ones(len(te), bool)), ('early', early[te]), ('late', ~early[te])):
                out.append({'fold': i, 'family': f, 'rep': rep, 'subset': sub,
                            'drop': auc(y[te][msk], base[msk]) - auc(y[te][msk], p[msk])})
    return out
R = Parallel(n_jobs=NJ)(delayed(perm_fold)(i, tr, te) for i, (tr, te) in enumerate(fl))
perm = pd.DataFrame([x for r in R for x in r])
pi = perm.groupby(['subset', 'family']).drop.agg(['mean', 'std']).reset_index()
fold_mean = perm.groupby(['subset', 'family', 'fold']).drop.mean().reset_index()
pi = pi.merge(fold_mean.groupby(['subset', 'family']).drop.agg(lo='min', hi='max').reset_index(), on=['subset', 'family'])

def cv_auc(cols_mask, sub=None):
    def one(tr, te):
        if sub is not None: tr = tr[sub[tr]]; te = te[sub[te]]
        m = gb().fit(X.loc[:, cols_mask].iloc[tr], y[tr]); return te, m.predict_proba(X.loc[:, cols_mask].iloc[te])[:, 1]
    R = Parallel(n_jobs=NJ)(delayed(one)(tr, te) for tr, te in fl)
    p = np.full(len(d), np.nan)
    for te, pp in R: p[te] = pp
    ok = ~np.isnan(p)
    return float(auc(y[ok], p[ok])), float(auc(y[ok & early], p[ok & early])), float(auc(y[ok & ~early], p[ok & ~early]))
abl = {}
for f in fams:
    abl['only_' + f] = cv_auc(np.array([fmap[c] == f for c in X.columns]))
    abl['without_' + f] = cv_auc(np.array([fmap[c] != f for c in X.columns]))
abl['only_position_interaction'] = cv_auc(np.array([fmap[c] in ('position', 'interaction_now', 'interaction_hist') for c in X.columns]))
abl['all'] = cv_auc(np.ones(X.shape[1], bool))
ITEM = ('pmod_c', 'authored', 'log_item_len', 'n_options', 'media_item')
is_item = np.array([any(c == f or c.startswith(f + '_') for f in ITEM) for c in X.columns])
abl['without_item_content'] = cv_auc(~is_item)
# matched-content sensitivity: views with a production match only
mt = d.matched.values == 1
abl['matched_only_all'] = cv_auc(np.ones(X.shape[1], bool), sub=mt)
abl['matched_only_without_content'] = cv_auc(np.array([fmap[c] != 'content' for c in X.columns]), sub=mt)
print(json.dumps(abl, indent=1))

# SHAP on a full-sample fit
import shap
m = gb().fit(X, y)
rng = np.random.default_rng(SEED); s = rng.choice(len(X), 4000, replace=False)
ex = shap.TreeExplainer(m); sv = ex.shap_values(X.iloc[s])
if isinstance(sv, list): sv = sv[1]
sv = np.asarray(sv)
imp = pd.DataFrame({'feature': X.columns, 'family': [fmap[c] for c in X.columns], 'mean_abs': np.abs(sv).mean(0)})
# direction: correlation between feature value and shap value
dirs = []
for j, c in enumerate(X.columns):
    xv = X.iloc[s][c].values
    dirs.append(np.corrcoef(xv, sv[:, j])[0, 1] if xv.std() > 0 and sv[:, j].std() > 0 else np.nan)
imp['direction'] = dirs
# early vs late shap
e = early[s]
imp['mean_abs_early'] = np.abs(sv[e]).mean(0); imp['mean_abs_late'] = np.abs(sv[~e]).mean(0)
imp = imp.sort_values('mean_abs', ascending=False)
imp.to_csv(os.path.join(OUTD, f'shap_importance_{MODE}.csv'), index=False)
np.save(os.path.join(DATA, f'shap_values_{MODE}.npy'), sv); np.save(os.path.join(DATA, f'shap_rows_{MODE}.npy'), s)
fam_shap = imp.groupby('family')[['mean_abs', 'mean_abs_early', 'mean_abs_late']].sum()
# conditional summaries for interpretation: observed hazard by binned key features
desc = {}
desc['hazard_by_prev_wrong'] = d.groupby(d.prev_n_wrong.clip(upper=2)).end.agg(['mean', 'size']).reset_index().to_dict('list')
desc['hazard_by_prev_busy_q'] = d.groupby(pd.qcut(d.prev_log_busy, 4, duplicates='drop'), observed=True).end.agg(['mean', 'size']).reset_index().astype(str).to_dict('list')
desc['hazard_by_dwell_q'] = d.groupby(pd.qcut(d.log_dwell, 5, duplicates='drop'), observed=True).end.agg(['mean', 'size']).reset_index().astype(str).to_dict('list')
desc['hazard_by_task'] = d.groupby('task_c').end.agg(['mean', 'size']).reset_index().to_dict('list')
desc['hazard_by_authored'] = d.groupby('authored').end.agg(['mean', 'size']).reset_index().to_dict('list')
json.dump({'perm': pi.to_dict('records'), 'ablation': abl, 'shap_family': fam_shap.reset_index().to_dict('records'),
           'shap_top': imp.head(25).to_dict('records'), 'desc': desc},
          open(os.path.join(OUTD, f'drivers_rq2_{MODE}.json'), 'w'), indent=1, default=str)
print(pi.round(4).to_string()); print(fam_shap.round(4)); print(imp.head(20).round(4).to_string())
