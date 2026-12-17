"""Psychological momentum family (plan.md, E4): does it add to the display-time hazard models, and which mechanism
carries the signal? Same folds, seeds and hyper-parameters as 10_models.py.
 Confirmatory: M3 + momentum vs M3 (CV AUC, paired learner-bootstrap difference, 95% CI excluding 0).
 Secondary: M4 likewise; temporal split; early (views 1-3) vs late; grouped permutation importance per mechanism with
 fold ranges; leave-one-mechanism-out refits; SHAP direction of each feature against its expected sign; top-10 SHAP
 features listed for the leakage check. Momentum features come from momentum.py; reference values that are learned
 across learners are fitted on the training rows only. Aggregates only are written."""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MECH, MOMENTUM, EXPECTED
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from scipy.stats import spearmanr
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT') or 1000); REPS = 5
d = load(); y = d.end.values; fl = folds(d); early = d.k.values <= 3
Xb, fmap = design(d)
S = sitting_table(d)
ST = static_features(d, CLEAN)


def features(tr, drop=None):
    F = pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]
    if drop: F = F.drop(columns=MECH[drop])
    return pd.concat([Xb, F], axis=1)


def model(name, seed):
    if name == 'M3':
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                                              l2_regularization=1.0, random_state=seed, early_stopping=False)
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features='sqrt', n_jobs=1, random_state=seed)


def run(tr, te, cfg, name='M3', perm=False):
    """Fit on tr, predict te (three seeds averaged). cfg: 'base', 'mom' or 'drop:<mechanism>'."""
    X = Xb if cfg == 'base' else features(tr, cfg.split(':')[1] if cfg.startswith('drop:') else None)
    ms = [model(name, s).fit(X.iloc[tr], y[tr]) for s in (1, 2, 3)]
    pred = lambda Z: np.mean([m.predict_proba(Z)[:, 1] for m in ms], axis=0)
    p = pred(X.iloc[te]); out = {'p': p}
    if perm:
        rng = np.random.default_rng(SEED); out['perm'] = {}
        for mech, cols in MECH.items():
            reps = []
            for _ in range(REPS):
                Z = X.iloc[te].copy(); Z[cols] = Z[cols].values[rng.permutation(len(te))]
                reps.append(pred(Z))
            out['perm'][mech] = reps
    return out


def oof(cfg, name='M3', perm=False):
    R = Parallel(n_jobs=NJ)(delayed(run)(tr, te, cfg, name, perm) for tr, te in fl)
    p = np.zeros(len(d)); P = {m: [np.zeros(len(d)) for _ in range(REPS)] for m in MECH} if perm else None
    for (tr, te), r in zip(fl, R):
        p[te] = r['p']
        if perm:
            for m in MECH:
                for j in range(REPS): P[m][j][te] = r['perm'][m][j]
    return p, P


rng0 = np.random.default_rng(SEED)
L = d.learner_id.unique(); IDX = d.groupby('learner_id').indices
BOOT = [np.concatenate([IDX[l] for l in rng0.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(p1, p0, mask=None):
    """Paired learner-bootstrap difference AUC(p1) - AUC(p0) on the rows in mask."""
    m = np.ones(len(d), bool) if mask is None else mask
    a = []
    for rows in BOOT:
        rows = rows[m[rows]]; yy = y[rows]
        if len(np.unique(yy)) > 1: a.append(auc(yy, p1[rows]) - auc(yy, p0[rows]))
    a = np.array(a)
    return {'d': float(auc(y[m], p1[m]) - auc(y[m], p0[m])), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


def summary(p):
    return {'auc': auc(y, p), 'auc_early': auc(y[early], p[early]), 'auc_late': auc(y[~early], p[~early])}


t0 = time.time(); res = {'n_rows': int(len(d)), 'n_momentum_features': len(MOMENTUM), 'mechanisms': MECH}
F_all = pd.concat([ST, foldfit_features(d, S, np.arange(len(d)))], axis=1)[MOMENTUM]
res['coverage'] = {'progress_known': float(ST.progress_known.mean()), 'section_known': float(ST.sec_known.mean()),
                   'new_section': float(ST.new_section.mean()), 'err_unresolved': float(ST.err_unresolved.mean()),
                   'mod_run_ge3': float((ST.mod_run >= 3).mean())}
pb, _ = oof('base'); pm, PERM = oof('mom', perm=True)
cached = pd.read_csv(os.path.join(DATA, f'pred_cv_end_{MODE}.csv.gz'))
res['base_vs_cached_M3_max_abs_diff'] = float(np.abs(cached.M3.values - pb).max())
rb, rm = oof('base', 'M4')[0], oof('mom', 'M4')[0]
res['auc'] = {'M3_base': summary(pb), 'M3_mom': summary(pm), 'M4_base': summary(rb), 'M4_mom': summary(rm)}
res['diff'] = {'M3_mom_vs_base': diff(pm, pb), 'M4_mom_vs_base': diff(rm, rb),
               'M3_mom_vs_base_early': diff(pm, pb, early), 'M3_mom_vs_base_late': diff(pm, pb, ~early),
               'M4_mom_vs_M3_mom': diff(rm, pm)}
print('CV done', round(time.time() - t0), 's', json.dumps(res['diff']['M3_mom_vs_base']), flush=True)

# grouped permutation importance per mechanism (AUC loss, mean over repeats; range of fold means)
fold_of = np.zeros(len(d), int)
for i, (_, te) in enumerate(fl): fold_of[te] = i
perm = []
for subset, msk in (('all', np.ones(len(d), bool)), ('early', early), ('late', ~early)):
    for m in MECH:
        loss = [auc(y[msk], pm[msk]) - auc(y[msk], P[msk]) for P in PERM[m]]
        fm = [np.mean([auc(y[msk & (fold_of == f)], pm[msk & (fold_of == f)]) - auc(y[msk & (fold_of == f)], P[msk & (fold_of == f)])
                       for P in PERM[m]]) for f in range(len(fl))]
        perm.append({'subset': subset, 'mechanism': m, 'mean': float(np.mean(loss)), 'lo': float(min(fm)), 'hi': float(max(fm))})
res['perm'] = perm

# leave-one-mechanism-out refits (M3)
res['drop'] = {m: {'auc': auc(y, oof(f'drop:{m}')[0])} for m in MECH}
for m in MECH: res['drop'][m]['delta_vs_mom'] = res['drop'][m]['auc'] - res['auc']['M3_mom']['auc']

# temporal split
tr, te, cut = temporal_split(d)
tb = run(tr, te, 'base')['p']; tm = run(tr, te, 'mom')['p']
rtb = run(tr, te, 'base', 'M4')['p']; rtm = run(tr, te, 'mom', 'M4')['p']
res['temporal'] = {'M3_base': auc(y[te], tb), 'M3_mom': auc(y[te], tm), 'M4_base': auc(y[te], rtb), 'M4_mom': auc(y[te], rtm)}
pt0 = np.full(len(d), np.nan); pt1 = pt0.copy(); pt0[te] = tb; pt1[te] = tm
tmask = np.zeros(len(d), bool); tmask[te] = True
res['diff']['M3_mom_vs_base_temporal'] = diff(np.nan_to_num(pt1), np.nan_to_num(pt0), tmask)

# SHAP direction (full-sample M3 with momentum, seed 1) and the top-10 features for the leakage check
import shap
Xf = pd.concat([Xb, F_all], axis=1)
mf = model('M3', 1).fit(Xf, y)
sample = np.random.default_rng(SEED).choice(len(d), min(4000, len(d)), replace=False)
sv = shap.TreeExplainer(mf).shap_values(Xf.iloc[sample])
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=Xf.columns).sort_values(ascending=False)
res['shap_top10'] = [{'feature': c, 'mean_abs': float(v), 'momentum': c in MOMENTUM} for c, v in imp.head(10).items()]
dirs = {}
for c in MOMENTUM:
    x = Xf[c].values[sample]; s = sv[:, Xf.columns.get_loc(c)]
    rho = spearmanr(x, s).statistic if np.std(x) > 0 else np.nan
    obs = 0 if (np.isnan(rho) or abs(rho) < 0.1) else int(np.sign(rho))
    exp = EXPECTED.get(c)
    verdict = 'no prediction' if exp is None else 'no clear direction' if obs == 0 else 'agrees' if obs == exp else 'opposite'
    dirs[c] = {'rho': None if np.isnan(rho) else float(rho), 'mean_abs_shap': float(np.abs(s).mean()), 'expected': exp, 'verdict': verdict}
res['shap_direction'] = dirs
res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(os.path.join(OUTD, 'momentum_e4.json'), 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('auc', 'diff', 'temporal', 'base_vs_cached_M3_max_abs_diff')}, indent=1))
print(pd.DataFrame(perm).query("subset == 'all'").round(4).to_string(index=False))
print(pd.DataFrame(dirs).T[['expected', 'verdict', 'rho']].to_string())
