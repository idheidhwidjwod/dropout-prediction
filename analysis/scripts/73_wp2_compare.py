"""WP2: comparison of models x feature sets for return vs. abandonment.

Same 1,023 sitting ends and same 5 learner-grouped folds as 40_rq3.py. Models: specified logit (MLE, our 11
features); ridge logistic regression and gradient boosting (settings of 40_rq3.py) on the current features, ours,
or both. 'gb | current' must reproduce the paper's reference AUC (.708).
Metrics: AUC with learner-bootstrap 95% CIs, paired AUC differences, Brier score, calibration (with CIs for the
calibration slope of the logit and the reference); plus a temporal split
restricted to sitting ends with 14 days of follow-up (see wp2_common.followup_temporal_split).
Writes analysis/output/wp2_compare.json (aggregates only).
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from common import auc, calib, OUTD, SEED
from wp2_common import (FEATURES, FOLLOW_D, B, load_all, current_features, followup_temporal_split, gb_model,
                        ridge_model, fit_logit, add_const, cv_predict, learner_bootstrap, ci95)

REF = 'gb | current'
LOGIT = 'logit | ours'

d, F, E = load_all()
Xc, _ = current_features(d, E)
Xo = F[FEATURES].reset_index(drop=True).astype(float)
SETS = {'current': Xc, 'ours': Xo, 'both': pd.concat([Xc, Xo], axis=1)}
y = F.y.values; groups = F.learner_id.values; fold = F.fold.values

# rebuild the folds of 40_rq3.py and check that they are the folds stored by 71
ref_fold = np.zeros(len(F), int)
for i, (_, te) in enumerate(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xc, y, groups)):
    ref_fold[te] = i
assert (ref_fold == fold).all(), 'folds differ from 40_rq3.py'

def logit(X, tr, te):
    return np.asarray(fit_logit(X.iloc[tr], y[tr]).predict(add_const(X.iloc[te])))

def sklearn_fn(make):
    return lambda X, tr, te: make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]

SPECS = [(LOGIT, logit, 'ours')]
for s in SETS:
    SPECS += [(f'ridge | {s}', sklearn_fn(ridge_model), s), (f'gb | {s}', sklearn_fn(gb_model), s)]

# out-of-fold predictions of every model (cross-validation), then the same models on the temporal split
P = {name: cv_predict(lambda tr, te, fn=fn, s=s: fn(SETS[s], tr, te), fold) for name, fn, s in SPECS}

ttr, tte, cut = followup_temporal_split(d, F)
print(f'temporal split: {len(ttr) + len(tte)} of {len(F)} ends have {FOLLOW_D} days of follow-up; '
      f'cut {str(cut)[:10]}')
print(f'  train: {len(ttr)} ends ({int(y[ttr].sum())} returned, {int(len(ttr) - y[ttr].sum())} abandoned)')
print(f'  test:  {len(tte)} ends ({int(y[tte].sum())} returned, {int(len(tte) - y[tte].sum())} abandoned)')
PT = {name: fn(SETS[s], ttr, tte) for name, fn, s in SPECS}

# AUC CIs and paired differences: every model vs the reference, plus two extra comparisons
pairs = [(n, REF) for n in P if n != REF] + [(LOGIT, 'gb | ours'), ('gb | both', 'gb | ours')]
A, D = learner_bootstrap(y, P, groups, pairs)
ci_cv = {n: ci95(v) for n, v in A.items()}; ci_diff = {p: ci95(v) for p, v in D.items()}
# calibration slope of the logit and of the reference, with CIs and their paired difference (same resamples as AUC)
S, DS = learner_bootstrap(y, {n: P[n] for n in (LOGIT, REF)}, groups, [(LOGIT, REF)],
                          metric=lambda yy, pp: calib(yy, pp)[1])
slope = {n: calib(y, P[n])[1] for n in (LOGIT, REF)}
At, _ = learner_bootstrap(y[tte], PT, groups[tte])
ci_t = {n: ci95(v) for n, v in At.items()}

rows = []
for n, p in P.items():
    c_int, c_slope = calib(y, p)
    dlo, dhi = ci_diff.get((n, REF), (np.nan, np.nan))
    rows.append({'model | features': n, 'AUC': auc(y, p), 'CI low': ci_cv[n][0], 'CI high': ci_cv[n][1],
                 'diff vs ref': auc(y, p) - auc(y, P[REF]) if n != REF else np.nan,
                 'diff CI low': dlo, 'diff CI high': dhi,
                 'Brier': float(np.mean((p - y) ** 2)), 'calib intercept': c_int, 'calib slope': c_slope})
T = pd.DataFrame(rows).set_index('model | features')
print(f'\n{len(F)} sitting ends, {len(np.unique(groups))} learners, B = {B} bootstrap draws')
print(f"check: '{REF}' reproduces the paper's reference: AUC = {auc(y, P[REF]):.3f} (expected .708)\n")
print('CROSS-VALIDATION (5 learner-grouped folds, same folds as 40_rq3.py)')
pd.set_option('display.width', 250)
print(T.round(3).to_string())

print('\nkey comparisons (AUC difference, 95% CI):')
for (x, z) in [(LOGIT, REF), ('gb | ours', REF), ('gb | both', REF), (LOGIT, 'gb | ours'), ('gb | both', 'gb | ours')]:
    lo, hi = ci_diff[(x, z)]
    flag = 'CI excludes 0' if (lo > 0 or hi < 0) else 'CI contains 0 (no evidence of a difference)'
    print(f'  {x}  minus  {z}: {auc(y, P[x]) - auc(y, P[z]):+.3f}  [{lo:+.3f} ; {hi:+.3f}]  -> {flag}')

print('\ncalibration slope (1 is ideal), 95% CI:')
for n in (LOGIT, REF):
    print(f'  {n}: {slope[n]:.2f}  [{ci95(S[n])[0]:.2f} ; {ci95(S[n])[1]:.2f}]')
lo, hi = ci95(DS[(LOGIT, REF)])
print(f'  {LOGIT}  minus  {REF}: {slope[LOGIT] - slope[REF]:+.2f}  [{lo:+.2f} ; {hi:+.2f}]')

TT = pd.DataFrame({'AUC': {n: auc(y[tte], p) for n, p in PT.items()},
                   'CI low': {n: ci_t[n][0] for n in PT}, 'CI high': {n: ci_t[n][1] for n in PT}})
print(f'\nTEMPORAL SPLIT (ends with {FOLLOW_D} days of follow-up; train before {str(cut)[:10]}: {len(ttr)} ends;'
      f' test: {len(tte)} ends)')
print(TT.round(3).to_string())

out = {'n': int(len(F)), 'n_learners': int(len(np.unique(groups))), 'B': B, 'reference': REF,
       'cv': T.reset_index().to_dict(orient='records'),
       'cv_diff_ci': {f'{x} - {z}': v for (x, z), v in ci_diff.items()},
       'calib_slope_ci': {n: ci95(S[n]) for n in S},
       'calib_slope_diff_ci': {f'{LOGIT} - {REF}': ci95(DS[(LOGIT, REF)])},
       'temporal': {'cut': str(cut), 'follow_up_days': FOLLOW_D, 'n_train': int(len(ttr)), 'n_test': int(len(tte)),
                    'auc': TT.reset_index().to_dict(orient='records')}}
json.dump(out, open(os.path.join(OUTD, 'wp2_compare.json'), 'w'), indent=1, default=float)
print('\nwritten:', os.path.join(OUTD, 'wp2_compare.json'))
