"""WP2: the 11 features for return vs. abandonment at the end of a sitting.

One row per `paused` or `abandoned` sitting end, with the same rows, order and folds as the return-vs-abandon
classifier of 40_rq3.py. Leakage rule: history features only use sittings that stopped before the current sitting
started; session features only use the views of the current sitting. Assertions stop the script if a rule is broken.
Writes analysis/data/wp2_features.csv.gz (git-ignored); prints aggregates only.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from common import load, DATA, SEED
from wp2_common import FEATURES, sitting_ends

FORBIDDEN = {'etype', 'return_h', 'completed_later', 'end', 'censored_end', 'source'}  # columns that encode the outcome

d = load()
S = pd.read_csv(os.path.join(DATA, 'sittings.csv.gz'))
S = S[S.sitting.isin(d.sitting)].copy()
for c in ('start', 'stop'):
    S[c] = pd.to_datetime(S[c], utc=True, format='ISO8601')
Si = S.set_index('sitting')

ends = sitting_ends(d)
F = pd.DataFrame(index=ends.index)
F['learner_id'] = ends.learner_id
F['lesson'] = ends.lesson
F['y'] = (ends.etype == 'paused').astype(int)  # 1 = returned, 0 = abandoned
F['start'] = Si.loc[F.index, 'start']

# same learner-grouped folds as 40_rq3.py (a learner is never in both training and test)
F['fold'] = -1
gkf = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for i, (_, te) in enumerate(gkf.split(F, F.y, F.learner_id.values)):
    F.iloc[te, F.columns.get_loc('fold')] = i

# ---- sitting and context features (only the views of the current sitting) ----
views = d[d.sitting.isin(F.index)].sort_values('ts')
views = views.assign(n_graded=views.n_correct + views.n_wrong)
agg = views.groupby('sitting').agg(n_correct=('n_correct', 'sum'), n_wrong=('n_wrong', 'sum'))
n_graded = (agg.n_correct + agg.n_wrong).reindex(F.index)
F['length_n'] = Si.loc[F.index, 'n_views']
F['length'] = np.log(F.length_n)
F['no_answer'] = (n_graded == 0).astype(int)
F['success_rate'] = (agg.n_correct.reindex(F.index) / n_graded).fillna(0.0)
# The order of attempts within a view is unknown: "ended on error" = the last graded view has a wrong answer
# and no correct one.
last_graded = views[views.n_graded > 0].groupby('sitting').tail(1).set_index('sitting')
F['ended_on_error'] = ((last_graded.n_wrong > 0) & (last_graded.n_correct == 0)).astype(int) \
    .reindex(F.index).fillna(0).astype(int)
F['guest'] = (ends.account_class == 'guest_or_anonymous').astype(int)
F['trial_lesson'] = (ends.lesson_class == 'public_sample').astype(int)

# ---- history features (all lessons; only sittings that stopped before the current one started) ----
cols = ('first_sitting', 'recency_days', 'frequency_n', 'other_lessons_n', 'returned_before', 'last_past_stop')
hist = {k: [] for k in cols}
by_learner = {l: s.sort_values('start') for l, s in S.groupby('learner_id')}
for sit, row in F.iterrows():
    s_all = by_learner[row.learner_id]
    t0 = row.start
    past = s_all[s_all.stop < t0]
    hist['first_sitting'].append(int(past.empty))
    hist['recency_days'].append(0.0 if past.empty else (t0 - past.stop.max()).total_seconds() / 86400)
    hist['frequency_n'].append(int((past.start >= t0 - pd.Timedelta(days=7)).sum()))
    hist['other_lessons_n'].append(int(past.loc[past.lesson != row.lesson, 'lesson'].nunique()))
    # a past sitting p was followed by a sitting q on the same lesson, q starting no later than t0
    returned = any(((s_all.lesson == p.lesson) & (s_all.start > p.stop) & (s_all.start <= t0)).any()
                   for _, p in past.iterrows())
    hist['returned_before'].append(int(returned))
    hist['last_past_stop'].append(past.stop.max() if len(past) else pd.NaT)
for k, v in hist.items():
    F[k] = v
# log scale for counts and durations (raw values are kept for the scenarios of 74_wp2_effects.py)
F['recency'] = np.log1p(F.recency_days)
F['frequency'] = np.log1p(F.frequency_n)
F['other_lessons'] = np.log1p(F.other_lessons_n)

# ---- leakage and consistency checks ----
assert not FORBIDDEN & set(FEATURES), 'a forbidden column is among the features'
assert len(F) == len(ends) and F.index.is_unique, 'rows do not match the sitting ends'
past_ok = F.last_past_stop.isna() | (pd.to_datetime(F.last_past_stop, utc=True) < F.start)
assert past_ok.all(), 'a "past" sitting stops after the current sitting starts'
assert (F.recency_days >= 0).all(), 'negative recency'
first = F.first_sitting == 1
assert (F.loc[first, ['recency_days', 'frequency_n', 'other_lessons_n', 'returned_before']] == 0).all().all(), \
    'a first sitting has a non-empty history'
assert F.success_rate.between(0, 1).all(), 'success rate outside [0, 1]'
assert (F.loc[F.no_answer == 1, ['success_rate', 'ended_on_error']] == 0).all().all(), \
    'a sitting without answers has a non-zero success rate or final error'
assert (F.length_n >= 1).all(), 'sitting without views'
assert not F[FEATURES + ['y', 'fold']].isna().any().any(), 'missing values'
assert set(F.fold) == set(range(5)), 'incomplete folds'
print('leakage and consistency checks: OK')

print(f'\n{len(F)} sitting ends, {F.learner_id.nunique()} learners, share returned = {F.y.mean():.3f}')
print('\nfeature summary:')
print(F[FEATURES].describe().T[['mean', 'min', 'max']].round(3).to_string())
print('\nmean of each feature by outcome (0 = abandoned, 1 = returned):')
print(F.groupby('y')[FEATURES].mean().T.round(3).to_string())
out_path = os.path.join(DATA, 'wp2_features.csv.gz')
F.drop(columns='last_past_stop').reset_index().to_csv(out_path, index=False)
print('\nwritten:', out_path)
