"""Shared helpers for the WP2 scripts (71-75, 79): feature lists, sitting ends, current features of 40_rq3.py,
temporal split, models, cross-validation and learner bootstrap."""
import os
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import load, design, fams_for, auc, DATA, SEED

# the 11 features, in three blocks (SESSION = features of the sitting itself)
HISTORY = ['first_sitting', 'recency', 'frequency', 'other_lessons', 'returned_before']
SESSION = ['length', 'ended_on_error', 'success_rate', 'no_answer']
CONTEXT = ['guest', 'trial_lesson']
FEATURES = HISTORY + SESSION + CONTEXT
FOLLOW_D = 14  # days of follow-up needed to label a sitting end "abandoned" (00_build.py)
B = int(os.environ.get('NBOOT_WP2', 1000))  # bootstrap draws; lower with NBOOT_WP2 for a quick test
# sitting summary columns added to the current features, as in 40_rq3.py
SIT_SUMMARY = ['sit_views', 'sit_wrong', 'sit_correct', 'sit_engaged_min', 'sit_subsecs', 'sit_busy_min']


def sitting_ends(d):
    """Last view of each `paused` or `abandoned` sitting (same rows and order as 40_rq3.py)."""
    last = d.sort_values('ts').groupby('sitting').tail(1).set_index('sitting')
    return last[last.etype.isin(['paused', 'abandoned'])].copy()


def load_features():
    """Feature table written by 71_wp2_features.py (one row per sitting end)."""
    return pd.read_csv(os.path.join(DATA, 'wp2_features.csv.gz'))


def load_all():
    """Views, our features (indexed by sitting) and the matching sitting ends."""
    d = load()
    F = load_features().set_index('sitting')
    E = sitting_ends(d)
    assert list(E.index) == list(F.index), 'rows differ from 40_rq3.py'
    return d, F, E


def current_features(d, E):
    """The current features of 40_rq3.py (exit-mode families + sitting summary) and a column -> family map."""
    g = d[d.sitting.isin(E.index)].groupby('sitting')
    summary = pd.DataFrame({'sit_views': g.size(), 'sit_wrong': g.n_wrong.sum(), 'sit_correct': g.n_correct.sum(),
                            'sit_engaged_min': g.engaged_ms.sum() / 60000, 'sit_subsecs': g.subsec_in_sit.max(),
                            'sit_busy_min': g.log_busy.apply(lambda s: np.expm1(s).sum() / 60)})
    E = E.join(summary)
    Xc, fmap = design(E.reset_index(), families=fams_for('exit'))
    Xc = pd.concat([Xc, E[SIT_SUMMARY].reset_index(drop=True)], axis=1)
    fmap.update({c: 'sit_summary' for c in SIT_SUMMARY})
    return Xc, fmap


def followup_temporal_split(d, F, q=0.7):
    """Temporal split restricted to sitting ends with FOLLOW_D days of follow-up (otherwise late ends cannot be
    labelled abandoned and the test set is almost all returns), cut at the q-quantile of their start dates.
    Returns train indices, test indices, cut date."""
    S = pd.read_csv(os.path.join(DATA, 'sittings.csv.gz'), usecols=['sitting', 'stop']).set_index('sitting')
    stop = pd.to_datetime(S.stop, utc=True, format='ISO8601').reindex(F.index)
    start = pd.to_datetime(F.start, utc=True, format='ISO8601')
    eligible = ((d.ts.max() - stop).dt.total_seconds() / 86400 >= FOLLOW_D).values
    cut = start[eligible].quantile(q)
    before = (start < cut).values
    return np.where(eligible & before)[0], np.where(eligible & ~before)[0], cut


def gb_model():
    """Gradient boosting with the settings of 40_rq3.py."""
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=7, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=1, early_stopping=False)


def ridge_model():
    """L2-penalized logistic regression on standardized features, settings of 40_rq3.py."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))


def add_const(X):
    """Add the intercept column (ASC) expected by statsmodels."""
    return sm.add_constant(X.astype(float), has_constant='add')


def fit_logit(X, y, groups=None):
    """Unpenalized logit by maximum likelihood; learner-clustered standard errors if groups is given."""
    kw = dict(cov_type='cluster', cov_kwds={'groups': pd.factorize(groups)[0]}) if groups is not None else {}
    return sm.Logit(y, add_const(X)).fit(disp=0, maxiter=500, **kw)


def cv_predict(fit_predict, fold):
    """Out-of-fold predictions; fit_predict(train_idx, test_idx) returns probabilities for test_idx."""
    p = np.zeros(len(fold))
    for k in np.unique(fold):
        tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
        p[te] = fit_predict(tr, te)
    return p


def learner_bootstrap(y, preds, groups, pairs=(), n_boot=B, seed=SEED, metric=auc):
    """Metric (AUC by default) of each prediction and paired differences over learner resamples (draws with a single
    class are skipped). Returns {name: [values]} and {(a, b): [metric(a) - metric(b)]}."""
    rng = np.random.default_rng(seed)
    learners = np.unique(groups)
    idx = pd.Series(np.arange(len(y))).groupby(groups).apply(np.array).to_dict()  # learner -> its rows
    A = {n: [] for n in preds}; D = {p: [] for p in pairs}
    for _ in range(n_boot):
        # draw learners with replacement and keep all their rows (rows of one learner are not independent)
        s = np.concatenate([idx[l] for l in rng.choice(learners, len(learners))])
        if len(np.unique(y[s])) < 2:
            continue
        a = {n: metric(y[s], p[s]) for n, p in preds.items()}
        for n in preds: A[n].append(a[n])
        for x, z in pairs: D[(x, z)].append(a[x] - a[z])
    return A, D


def ci95(values):
    """95% percentile interval of bootstrap values."""
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))) if len(values) else (np.nan, np.nan)
