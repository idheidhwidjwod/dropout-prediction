"""WP2: joint block tests.

For each block of features (history, sitting, context): full model vs. model without the block.
Likelihood-ratio test and learner-clustered Wald test, AIC, BIC, and cross-validated AUC without the block.
Writes analysis/output/wp2_checks.json (aggregates only).
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(__file__))
from common import OUTD, auc
from wp2_common import HISTORY, SESSION, CONTEXT, FEATURES as FULL, load_features, fit_logit, add_const, cv_predict

F = load_features()
y = F.y.values
groups = F.learner_id.values
fold = F.fold.values
N = len(F)

def fit(D, yy, cols, cluster=None):
    """Logit on the given columns; learner-clustered standard errors if cluster is given."""
    return fit_logit(D[cols], yy, cluster)

def cv_pred(cols):
    """Out-of-fold predictions of the logit on the given columns (same 5 folds)."""
    return cv_predict(lambda tr, te: fit(F.iloc[tr], y[tr], cols).predict(add_const(F.iloc[te][cols])), fold)

print('JOINT BLOCK TESTS (full model vs. model without the block)')
full = fit(F, y, FULL)
full_cl = fit(F, y, FULL, cluster=groups)
K_full = len(full.params)
rows = [{'model': 'full', 'K': K_full, 'LL': full.llf, 'AIC': 2 * K_full - 2 * full.llf,
         'BIC': K_full * np.log(N) - 2 * full.llf, 'CV AUC': auc(y, cv_pred(FULL))}]
for name, block in (('without history', HISTORY), ('without session', SESSION), ('without context', CONTEXT)):
    cols = [c for c in FULL if c not in block]
    r = fit(F, y, cols)
    K = len(r.params)
    lr = 2 * (full.llf - r.llf)
    w = full_cl.wald_test(', '.join(f'{c} = 0' for c in block), scalar=True)
    rows.append({'model': name, 'K': K, 'LL': r.llf, 'AIC': 2 * K - 2 * r.llf, 'BIC': K * np.log(N) - 2 * r.llf,
                 'CV AUC': auc(y, cv_pred(cols)), 'df': len(block),
                 'LR': lr, 'p (LR)': chi2.sf(lr, len(block)),
                 'clustered Wald': float(w.statistic), 'p (Wald)': float(w.pvalue)})
T = pd.DataFrame(rows).set_index('model')
pd.set_option('display.width', 250)
print(T.round({'LL': 1, 'AIC': 1, 'BIC': 1, 'CV AUC': 3, 'LR': 1, 'clustered Wald': 1}).to_string())

json.dump({'blocks': T.reset_index().to_dict(orient='records')}, open(os.path.join(OUTD, 'wp2_checks.json'), 'w'),
          indent=1, default=float)
print('\nwritten:', os.path.join(OUTD, 'wp2_checks.json'))
