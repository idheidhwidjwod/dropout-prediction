"""Checks asked for by the 26 Oct 2026 reviewer pass (all from the cached tables; nothing refitted):
 (1) returns after 14 days and a fixed 14-day window for pause vs abandonment;
 (2) lesson-level vs platform-level abandonment (does the learner view another lesson afterwards?);
 (3) match status by end inside the production window and by position;
 (4) learner-cluster bootstrap intervals for the RQ3 contrasts (paused vs abandoned ends)."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
d = load(); S = pd.read_csv(os.path.join(DATA, 'sittings.csv.gz')); S = S[S.sitting.isin(d.sitting)].copy()
for c in ('start', 'stop'): S[c] = pd.to_datetime(S[c], utc=True, format='ISO8601')
END = d.ts.max(); res = {}
# (1) returns after 14 days; fixed-window relabel
fu = (END - S.stop).dt.total_seconds() / 86400
pa = S[S.etype == 'paused']
res['paused_return_over_14d_share'] = float((pa.return_h > 14 * 24).mean())
res['paused_return_over_14d_n'] = int((pa.return_h > 14 * 24).sum())
long = pa[fu[pa.index] >= 14]       # pauses with at least 14 days of follow-up, comparable to abandoned ends
res['paused_with_14d_followup_n'] = int(len(long)); res['paused_with_14d_followup_return_over_14d_share'] = float((long.return_h > 14 * 24).mean())
fixed = S.etype.copy()
fixed[(S.etype == 'paused') & (S.return_h > 14 * 24)] = 'abandoned'           # returned only after the window
fixed[(S.etype == 'paused') & (S.return_h <= 14 * 24) & (fu < 14)] = 'paused' # unchanged
fixed[(S.etype == 'abandoned')] = 'abandoned'
cl = fixed[fixed != 'censored']
res['fixed_window_share'] = cl.value_counts(normalize=True).to_dict(); res['fixed_window_counts'] = cl.value_counts().to_dict()
nc = cl[cl != 'completed']; res['fixed_window_noncompleted_return'] = float((nc == 'paused').mean())
# (2) platform-level activity after an abandoned (lesson-level) end
lv = d.groupby('learner_id').ts.max(); ll = d.groupby(['learner_id', 'lesson']).ts.max()
ab = S[S.etype == 'abandoned']
later_other = [(lv[r.learner_id] > r.stop) for r in ab.itertuples()]
res['abandoned_n'] = int(len(ab)); res['abandoned_then_other_lesson_share'] = float(np.mean(later_other))
# learner-level: learners whose last sitting in the data is an abandoned end
last_sit = S.sort_values('stop').groupby('learner_id').tail(1)
res['learners_last_sitting_abandoned_share'] = float((last_sit.etype == 'abandoned').mean())
# (3) match status
b = json.load(open(os.path.join(OUTD, 'build.json'))); pf = pd.Timestamp(b['prod_first_play'])
w = d[d.ts >= pf]
res['match_in_window_by_end'] = w.groupby('end').matched.mean().to_dict()
res['unmatched_total'] = int((d.matched == 0).sum()); res['unmatched_before_window'] = int(((d.matched == 0) & (d.ts < pf)).sum())
res['unmatched_in_window_by_task'] = w[w.matched == 0].task_c.value_counts().head(6).to_dict()
res['match_in_window_by_task'] = w.groupby('task_c').matched.mean().round(3).to_dict()
res['match_in_window_first_view'] = float(w[w.k == 1].matched.mean()); res['match_in_window_later_view'] = float(w[w.k > 1].matched.mean())
# end views that are unmatched in window: are they also at a subsection boundary (ci == 0) or a new attempt?
ue = w[(w.matched == 0) & (w.end == 1)]
res['unmatched_end_views_in_window'] = int(len(ue)); res['unmatched_end_ci_zero_share'] = float((ue.ci == 0).mean()) if len(ue) else None
res['unmatched_in_window_ci_zero_share'] = float((w[w.matched == 0].ci == 0).mean()); res['matched_in_window_ci_zero_share'] = float((w[w.matched == 1].ci == 0).mean())
res['hazard_in_window_matched'] = float(w[w.matched == 1].end.mean()); res['hazard_in_window_unmatched'] = float(w[w.matched == 0].end.mean())
# (4) learner-cluster bootstrap for the RQ3 contrasts
last = d.sort_values('ts').groupby('sitting').tail(1).set_index('sitting')
E = last[last.etype.isin(['paused', 'abandoned'])].copy()
g = d[d.sitting.isin(E.index)].groupby('sitting')
E['sit_views'] = g.size(); E['sit_engaged_min'] = g.engaged_ms.sum() / 60000
E['single'] = (E.sit_views == 1).astype(float); E['guest'] = (E.account_class == 'guest_or_anonymous').astype(float)
E['sample'] = (E.lesson_class == 'public_sample').astype(float); E['prior'] = (E.prior_sittings > 0).astype(float)
E['ab'] = (E.etype == 'abandoned').astype(int)
rng = np.random.default_rng(SEED); L = E.learner_id.unique(); idx = E.reset_index().groupby('learner_id').indices
def contrast(col, stat):
    v = E[col].values; a = E.ab.values; out = []
    for _ in range(1000):
        rows = np.concatenate([idx[l] for l in rng.choice(L, len(L), replace=True)])
        x, y = v[rows][a[rows] == 1], v[rows][a[rows] == 0]
        out.append((np.median(x) - np.median(y)) if stat == 'median' else (x.mean() - y.mean()))
    return {'d': float(np.mean(out)), 'lo': float(np.percentile(out, 2.5)), 'hi': float(np.percentile(out, 97.5))}
res['contrast_ci'] = {'views_median': contrast('sit_views', 'median'), 'engaged_median': contrast('sit_engaged_min', 'median'),
                      'single_share': contrast('single', 'mean'), 'guest_share': contrast('guest', 'mean'),
                      'sample_share': contrast('sample', 'mean'), 'prior_share': contrast('prior', 'mean')}
# (5) first-view share of abandonment events and of the flagged views (question 5)
da = d[d.etype != 'censored']; ya = (da.end == 1) & (da.etype == 'abandoned')
res['abandon_events_first_view_share'] = float((da.k[ya] == 1).mean())
res['abandon_events_guest_share'] = float((da.account_class[ya] == 'guest_or_anonymous').mean())
res['abandon_events_sample_share'] = float((da.lesson_class[ya] == 'public_sample').mean())
json.dump(res, open(os.path.join(OUTD, 'review_checks.json'), 'w'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
