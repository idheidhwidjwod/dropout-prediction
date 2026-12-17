"""WP2: probability effects of the 11 logit features (average marginal effects).

For each feature, two ceteris-paribus scenarios: 0 vs 1 for binary features, 1st vs 3rd quartile of the raw value
for continuous ones. P(return) is computed for every relevant sitting end under both scenarios and averaged.
History features are evaluated on learners with a history; ended_on_error and success_rate on sittings with at
least one graded answer. 95% CIs: learner bootstrap (resample learners, re-estimate, recompute).
Writes analysis/output/wp2_effects.json (aggregates only).
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import OUTD, SEED
from wp2_common import FEATURES, B, load_features, fit_logit

F = load_features()
y = F.y.values
groups = F.learner_id.values

def fit(D, yy):
    """Coefficients of the full logit (intercept first)."""
    return fit_logit(D[FEATURES], yy).params.values

def prob(b, D):
    """P(return) of each row for coefficients b."""
    return 1 / (1 + np.exp(-(b[0] + D[FEATURES].astype(float).values @ b[1:])))

def quartiles(col, mask):
    """1st and 3rd quartile of a raw value; if they are equal, the 90th percentile is used as the high value."""
    v = F.loc[mask, col]
    lo, hi = np.percentile(v, [25, 75], method='nearest')
    if lo == hi:
        hi = np.percentile(v, 90, method='nearest')
    return float(lo), float(hi)

# rows on which each effect is averaged
has_history = lambda D: D.first_sitting == 0
answered = lambda D: D.no_answer == 0
all_rows = lambda D: np.ones(len(D), bool)

r_lo, r_hi = quartiles('recency_days', F.first_sitting == 0)
f_lo, f_hi = quartiles('frequency_n', F.first_sitting == 0)
o_lo, o_hi = quartiles('other_lessons_n', F.first_sitting == 0)
l_lo, l_hi = quartiles('length_n', np.ones(len(F), bool))
s_lo, s_hi = quartiles('success_rate', F.no_answer == 0)
s_med = float(F.loc[F.no_answer == 0, 'success_rate'].median())

# (feature, description, relevant rows, low scenario, high scenario)
# first_sitting and no_answer are combined scenarios: a first sitting has no history, and a sitting without answers
# has a success rate of 0 (otherwise the scenario would describe an impossible learner).
SCENARIOS = [
    ('first_sitting', 'has a history -> first sitting', all_rows,
     {'first_sitting': 0},
     {'first_sitting': 1, 'recency': 0, 'frequency': 0, 'other_lessons': 0, 'returned_before': 0}),
    ('recency', f'{r_lo:.1f} -> {r_hi:.1f} days since previous sitting', has_history,
     {'recency': np.log1p(r_lo)}, {'recency': np.log1p(r_hi)}),
    ('frequency', f'{f_lo:.0f} -> {f_hi:.0f} sittings in previous 7 days', has_history,
     {'frequency': np.log1p(f_lo)}, {'frequency': np.log1p(f_hi)}),
    ('other_lessons', f'{o_lo:.0f} -> {o_hi:.0f} other lessons seen before', has_history,
     {'other_lessons': np.log1p(o_lo)}, {'other_lessons': np.log1p(o_hi)}),
    ('returned_before', 'never returned -> already returned to a lesson', has_history,
     {'returned_before': 0}, {'returned_before': 1}),
    ('length', f'{l_lo:.0f} -> {l_hi:.0f} views in the sitting', all_rows,
     {'length': np.log(l_lo)}, {'length': np.log(l_hi)}),
    ('ended_on_error', 'last answer correct -> wrong', answered,
     {'ended_on_error': 0}, {'ended_on_error': 1}),
    ('success_rate', f'success rate {s_lo:.2f} -> {s_hi:.2f}', answered,
     {'success_rate': s_lo}, {'success_rate': s_hi}),
    ('no_answer', f'answered (rate {s_med:.2f}, ended correct) -> no answer', all_rows,
     {'no_answer': 0, 'success_rate': s_med, 'ended_on_error': 0},
     {'no_answer': 1, 'success_rate': 0, 'ended_on_error': 0}),
    ('guest', 'regular account -> guest', all_rows, {'guest': 0}, {'guest': 1}),
    ('trial_lesson', 'regular lesson -> public trial lesson', all_rows, {'trial_lesson': 0}, {'trial_lesson': 1}),
]

def effects(b, D):
    """For each scenario: mean P(return) under the low and high values, their difference, and the number of rows."""
    out = {}
    for var, _, mask, lo, hi in SCENARIOS:
        m = np.asarray(mask(D))
        Dl = D.loc[m].copy(); Dh = D.loc[m].copy()
        for c, v in lo.items(): Dl[c] = v
        for c, v in hi.items(): Dh[c] = v
        pl, ph = prob(b, Dl).mean(), prob(b, Dh).mean()
        out[var] = (pl, ph, ph - pl, int(m.sum()))
    return out

b0 = fit(F, y)
E0 = effects(b0, F)

# learner bootstrap: resample learners, re-estimate the logit, recompute the effects
rng = np.random.default_rng(SEED)
L = np.unique(groups)
idx = pd.Series(np.arange(len(F))).groupby(groups).apply(np.array).to_dict()
BS = {v: [] for v in FEATURES}
n_fail = 0
for _ in range(B):
    s = np.concatenate([idx[l] for l in rng.choice(L, len(L))])
    D = F.iloc[s].reset_index(drop=True)
    try:
        b = fit(D, y[s])
    except Exception:
        n_fail += 1
        continue
    for v, (_, _, e, _) in effects(b, D).items():
        BS[v].append(e)

rows = []
for var, desc, *_ in SCENARIOS:
    pl, ph, e, n = E0[var]
    lo, hi = np.percentile(BS[var], [2.5, 97.5])
    rows.append({'feature': var, 'scenario': desc, 'n rows': n, 'P low': pl, 'P high': ph,
                 'effect (points)': 100 * e, 'CI low': 100 * lo, 'CI high': 100 * hi,
                 'CI excludes 0': bool(lo > 0 or hi < 0)})
T = pd.DataFrame(rows).set_index('feature')
T = T.reindex(T['effect (points)'].abs().sort_values(ascending=False).index)
print(f'{len(F)} sitting ends, {len(L)} learners; observed mean P(return) = {y.mean():.3f}')
print(f'bootstrap: {B} learner draws ({n_fail} estimation failures)\n')
print('PROBABILITY EFFECTS (average over relevant rows, ceteris paribus)')
pd.set_option('display.width', 250)
print(T.round({'P low': 3, 'P high': 3, 'effect (points)': 1, 'CI low': 1, 'CI high': 1}).to_string())

out = {'n': int(len(F)), 'B': B, 'n_fail': n_fail, 'effects': T.reset_index().to_dict(orient='records')}
json.dump(out, open(os.path.join(OUTD, 'wp2_effects.json'), 'w'), indent=1, default=float)
print('\nwritten:', os.path.join(OUTD, 'wp2_effects.json'))
