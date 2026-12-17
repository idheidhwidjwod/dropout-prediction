"""E14 (plan.md): answer history (from WP1's typed / submitted signal), moved to display time.
 (a) improved E8 model + AH vs improved; (b) + shuffled AH (control); (c) + AH vs paper M3. CV + temporal split,
 paired learner bootstrap. Descriptive end rates and SHAP directions. Writes output/answer_history_e14.json."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from answer_history import view_submissions, history_features, AH
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import spearmanr
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT') or 1000)
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
picks = [f['best'] for f in TU['folds']]; TUNED = TU['settings'][max(set(picks), key=picks.count)]
EXPECTED = {'ah_prev_submitted': -1, 'ah_prev_typed': -1, 'ah_prev_log_chars': -1, 'ah_prev_rel_log_chars': -1,
            'ah_n_typed': -1, 'ah_frac_submitted': -1, 'ah_since_submit': 1}


def X_for(d, Xb, S, ST, tr, extra):
    parts = [Xb, pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]] + ([extra] if extra is not None else [])
    return pd.concat(parts, axis=1)


def fit_pred(d, y, Xb, S, ST, tr, te, cfg, extra):
    X = X_for(d, Xb, S, ST, tr, extra).values
    return np.mean([HistGradientBoostingClassifier(**cfg, random_state=s, early_stopping=False).fit(X[tr], y[tr])
                    .predict_proba(X[te])[:, 1] for s in (1, 2, 3)], axis=0)


def boot_sets(d, rows=None):
    dd = d if rows is None else d.iloc[rows].reset_index(drop=True)
    L = dd.learner_id.unique(); IDX = dd.groupby('learner_id').indices; rng = np.random.default_rng(SEED + 4)
    return [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(y, p1, p0, BOOT):
    a = [auc(y[r], p1[r]) - auc(y[r], p0[r]) for r in BOOT if len(np.unique(y[r])) > 1]
    return {'d': float(auc(y, p1) - auc(y, p0)), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


d = load(); y = d.end.values; fl = folds(d)
Xb, S, ST = design(d)[0], sitting_table(d), static_features(d, CLEAN)
V = view_submissions(d, CLEAN); F = history_features(d, V)
Fs = pd.DataFrame(F.values[np.random.default_rng(SEED + 14).permutation(len(F))], index=F.index, columns=AH)
res = {'n_views_with_submission': int(V.first_submit.notna().sum()), 'n_views_prev_submitted': int(F.ah_prev_submitted.sum())}

# descriptive: end rate at view k >= 2 by whether the previous view had a known submission
k2 = d.k.values >= 2
res['end_rate_k2'] = {str(int(v)): {'n': int((k2 & (F.ah_prev_submitted.values == v)).sum()),
                                    'end_rate': float(y[k2 & (F.ah_prev_submitted.values == v)].mean())} for v in (0, 1)}


def oof(extra):
    R = Parallel(n_jobs=NJ)(delayed(fit_pred)(d, y, Xb, S, ST, tr, te, TU['settings'][TU['folds'][f]['best']], extra)
                            for f, (tr, te) in enumerate(fl))
    p = np.zeros(len(d))
    for (_, te), r in zip(fl, R): p[te] = r
    return p


cv = pd.read_csv(os.path.join(DATA, 'pred_cv_end_display.csv.gz')); assert (cv.y.values == y).all()
p_imp, p_ah, p_sh = oof(None), oof(F), oof(Fs); BOOT = boot_sets(d)
res['cv'] = {'auc_paper_M3': auc(y, cv.M3.values), 'auc_improved': auc(y, p_imp), 'auc_improved_ah': auc(y, p_ah),
             'auc_improved_shuffled_ah': auc(y, p_sh),
             'a_ah_vs_improved': diff(y, p_ah, p_imp, BOOT), 'b_ah_vs_shuffled': diff(y, p_ah, p_sh, BOOT),
             'shuffled_vs_improved': diff(y, p_sh, p_imp, BOOT), 'c_ah_vs_paper': diff(y, p_ah, cv.M3.values, BOOT)}
print('cv', json.dumps(res['cv']), flush=True)

tp = pd.read_csv(os.path.join(DATA, 'pred_temporal_end_display.csv.gz'))
tr, te, _ = temporal_split(d); assert (tp.row.values == te).all(); yt = y[te]; BT = boot_sets(d, te)
cfg = TU['temporal']['setting']
t_imp, t_ah, t_sh = (fit_pred(d, y, Xb, S, ST, tr, te, cfg, e) for e in (None, F, Fs))
res['temporal'] = {'auc_paper_M3': auc(yt, tp.M3.values), 'auc_improved': auc(yt, t_imp), 'auc_improved_ah': auc(yt, t_ah),
                   'a_ah_vs_improved': diff(yt, t_ah, t_imp, BT), 'b_ah_vs_shuffled': diff(yt, t_ah, t_sh, BT),
                   'c_ah_vs_paper': diff(yt, t_ah, tp.M3.values, BT)}
print('temporal', json.dumps(res['temporal']), flush=True)

# SHAP direction and top-10 (leakage check), full-sample model with AH, tuned setting, seed 1
import shap
Xf = X_for(d, Xb, S, ST, np.arange(len(d)), F)
mf = HistGradientBoostingClassifier(**TUNED, random_state=1, early_stopping=False).fit(Xf.values, y)
sample = np.random.default_rng(SEED).choice(len(d), min(4000, len(d)), replace=False)
sv = shap.TreeExplainer(mf).shap_values(Xf.values[sample]); sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=Xf.columns).sort_values(ascending=False)
res['shap_top10'] = [{'feature': c, 'mean_abs': float(v), 'ah': c in AH} for c, v in imp.head(10).items()]
dirs = {}
for c in AH:
    x = Xf[c].values[sample]; s = sv[:, Xf.columns.get_loc(c)]
    rho = spearmanr(x, s).statistic if np.std(x) > 0 else np.nan
    obs = 0 if (np.isnan(rho) or abs(rho) < 0.1) else int(np.sign(rho)); exp = EXPECTED.get(c)
    dirs[c] = {'rho': None if np.isnan(rho) else float(rho), 'mean_abs_shap': float(np.abs(s).mean()), 'rank': int(imp.index.get_loc(c)) + 1,
               'expected': exp, 'verdict': 'no prediction' if exp is None else 'no clear direction' if obs == 0 else 'agrees' if obs == exp else 'opposite'}
res['shap_direction'] = dirs
json.dump(res, open(os.path.join(OUTD, 'answer_history_e14.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('cv', 'temporal')}, indent=1))
