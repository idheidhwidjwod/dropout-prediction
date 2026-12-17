"""WP2: binary logit for return vs. abandonment, estimated by maximum likelihood.

V_abandon = 0, V_return = ASC + sum_j beta_j x_j. Estimated signs are compared with the expected signs (EXPECTED).
1. Nested models (null, base, full): log-likelihood, rho^2, adjusted rho^2, AIC, likelihood-ratio tests.
2. Full-model coefficients with learner-clustered standard errors (repeated choices per learner).
3. Cross-validated AUC on the same 5 folds as 40_rq3.py.
Prints aggregates only; writes no file.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(__file__))
from common import auc
from wp2_common import load_features, fit_logit, add_const

F = load_features()
y = F.y.values
groups = F.learner_id.values  # for learner-clustered standard errors
N = len(F)

EXPECTED = {'first_sitting': '-', 'recency': '-', 'frequency': '+', 'other_lessons': '?', 'returned_before': '+',
            'length': '+', 'ended_on_error': '-', 'success_rate': '+', 'no_answer': '?',
            'guest': '-', 'trial_lesson': '-'}  # '?' = open hypothesis
MODELS = {'0. null': [],
          '1. base': ['first_sitting', 'recency', 'length', 'guest'],
          '2. full': list(EXPECTED)}

def fit(cols, D=F, yy=y, cluster=None):
    """Logit on the given columns (with intercept); learner-clustered standard errors if cluster is given."""
    return fit_logit(D[cols], yy, cluster)

LL0 = N * np.log(0.5)  # all parameters at 0
res = {name: fit(cols, cluster=groups) for name, cols in MODELS.items()}
LLc = res['0. null'].llf
rows = []
for name, r in res.items():
    K = len(r.params)
    rows.append({'model': name, 'K': K, 'LL': r.llf, 'AIC': 2 * K - 2 * r.llf,
                 'rho2 (vs LL(0))': 1 - r.llf / LL0, 'adj. rho2 (vs LL(0))': 1 - (r.llf - K) / LL0,
                 'rho2 (vs ASC only)': 1 - r.llf / LLc})
print(f'{N} sitting ends, {F.learner_id.nunique()} learners; LL(0) = {LL0:.1f}\n')
print(pd.DataFrame(rows).set_index('model').round(3).to_string())

print('\nlikelihood-ratio tests:')
for a, b in (('0. null', '1. base'), ('1. base', '2. full')):
    lr = 2 * (res[b].llf - res[a].llf); df = len(res[b].params) - len(res[a].params)
    print(f'  {b} vs {a}: LR = {lr:.1f}, df = {df}, p = {chi2.sf(lr, df):.2g}')

r = res['2. full']
def verdict(var, b, p):
    """Compare a significant coefficient (5%) with its expected sign."""
    exp = EXPECTED.get(var)
    if p >= 0.05:
        return 'not signif.'
    s = '+' if b > 0 else '-'
    if exp == '?':
        return f'signif. ({s})'
    return 'confirmed' if s == exp else 'REVERSED'
tab = pd.DataFrame({'beta': r.params, 'std. err.': r.bse, 'z': r.tvalues, 'p': r.pvalues})
tab = tab.rename(index={'const': 'ASC'})
tab['expected'] = [EXPECTED.get(v, '') for v in tab.index]
tab['verdict'] = [verdict(v, tab.loc[v, 'beta'], tab.loc[v, 'p']) if v != 'ASC' else '' for v in tab.index]
print('\nfull model (learner-clustered standard errors):')
print(tab.round(3).to_string())

C = F[list(EXPECTED)].corr().abs()
pairs = [(a, b, C.loc[a, b]) for i, a in enumerate(C.index) for b in C.index[i + 1:] if C.loc[a, b] > 0.6]
print('\nfeature pairs with |correlation| > 0.6:', ', '.join(f'{a}/{b} ({c:.2f})' for a, b, c in pairs) or 'none')

print('\ncross-validated AUC (same 5 folds as the reference):')
for name in ('1. base', '2. full'):
    p = np.zeros(N)
    for k in range(5):
        tr, te = F.fold.values != k, F.fold.values == k
        m = fit(MODELS[name], D=F[tr], yy=y[tr])
        p[te] = m.predict(add_const(F[te][MODELS[name]]))
    print(f'  {name}: AUC = {auc(y, p):.3f}')
print('  reference (40_rq3.py): gradient boosting .708 (full comparison with CIs in 73_wp2_compare.py)')
