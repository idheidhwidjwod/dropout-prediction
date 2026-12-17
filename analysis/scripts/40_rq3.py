"""RQ3: leave types. End-type shares, return delays, validation against production attempt outcomes,
sitting-end classifier (returned vs abandoned), feature contrasts."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
d = load(); S = pd.read_csv(os.path.join(DATA, 'sittings.csv.gz'))
S = S[S.sitting.isin(d.sitting)].copy()
for c in ('start', 'stop'): S[c] = pd.to_datetime(S[c], utc=True, format='ISO8601')
res = {}
res['etype_counts'] = S.etype.value_counts().to_dict()
res['n_sittings'] = len(S)
ended = S[S.etype != 'censored']
res['etype_share_uncensored'] = (ended.etype.value_counts(normalize=True)).to_dict()
rh = S.loc[S.etype == 'paused', 'return_h']
res['return_h'] = {'median': float(rh.median()), 'q25': float(rh.quantile(.25)), 'q75': float(rh.quantile(.75)),
                   'within_24h': float((rh <= 24).mean()), 'within_2h': float((rh <= 2).mean()),
                   'over_7d': float((rh > 168).mean())}
res['paused_then_completed'] = float(S.loc[S.etype == 'paused', 'completed_later'].mean())
# same attempt vs new attempt on return
d_first = d.groupby('sitting').agg(attempt=('attempt', 'first'), learner_id=('learner_id', 'first'), lesson=('lesson', 'first'), start=('ts', 'min')).reset_index()
nxt = d_first.sort_values('start').groupby(['learner_id', 'lesson']).attempt.shift(-1)
d_first['next_same_attempt'] = (nxt == d_first.sort_values('start').attempt).reindex(d_first.index)
p_ids = set(S.loc[S.etype == 'paused', 'sitting'])
res['paused_return_same_attempt'] = float(d_first[d_first.sitting.isin(p_ids)].next_same_attempt.mean())
# views per sitting by type
nv = S.groupby('etype').n_views.median().to_dict(); res['median_views_by_type'] = nv
res['single_view_share_by_type'] = S.groupby('etype').n_views.apply(lambda s: float((s == 1).mean())).to_dict()
# per-learner: share of learners whose every sitting ended in abandonment, etc.
lt = S[S.etype != 'censored'].groupby('learner_id').etype.agg(lambda s: set(s))
res['learners_uncensored'] = int(len(lt))
res['learners_only_abandon'] = float(lt.apply(lambda s: s == {'abandoned'}).mean())
# lesson-level: learner x lesson outcome (completed at some point)
ll = S.groupby(['learner_id', 'lesson']).etype.agg(lambda s: 'completed' if 'completed' in set(s) else ('open' if 'censored' in set(s) else 'not_completed'))
res['learner_lesson_pairs'] = int(len(ll)); res['learner_lesson_completed_share'] = float((ll == 'completed').mean())
# naive "every sitting end is dropout" overcount: share of non-completed ends followed by a return
nc = ended[ended.etype != 'completed']
res['noncompleted_ends_that_return'] = float((nc.etype == 'paused').mean())

# ---- validation against production attempts (exact join on the shared attempt id, CLEANING.md section 9) ----
pa = pd.read_csv(os.path.join(CLEAN, 'prod', 'lesson_attempts.csv'))
fa = d.groupby('attempt').agg(lesson=('lesson', 'first')).reset_index()
mm = fa.merge(pa[['attempt', 'ended_reason', 'attempt_number']], on='attempt', how='left')
res['prod_attempt_match_rate'] = float(mm.attempt.isin(pa.attempt).mean())
res["prod_attempts_in_window"] = int(len(fa))
mm['ph_completed'] = mm.attempt.map(d.groupby('attempt').etype.apply(lambda s: (s == 'completed').any()))
# open attempts (no ended_reason yet) cannot be scored; scored set = completed / abandoned / reset
res['prod_open_attempts'] = int(mm.ended_reason.isna().sum())
mm = mm[mm.ended_reason.notna()].copy(); res['prod_attempt_match_n'] = int(len(mm))
mm['prod_completed'] = mm.ended_reason.eq('completed')
ct = pd.crosstab(mm.ph_completed, mm.prod_completed)
res['validation_crosstab'] = {f'{a}_{b}': int(ct.loc[a, b]) if a in ct.index and b in ct.columns else 0 for a in (True, False) for b in (True, False)}
res['validation_agreement'] = float((mm.ph_completed == mm.prod_completed).mean())
pc = mm[mm.prod_completed]; res['validation_recall_prod_completed'] = float(pc.ph_completed.mean()) if len(pc) else None
ph = mm[mm.ph_completed]; res['validation_precision'] = float(ph.prod_completed.mean()) if len(ph) else None
res['prod_ended_reason_matched'] = mm.ended_reason.fillna('open').value_counts().to_dict()

# ---- sitting-end classifier: returned vs abandoned (features at the last view, both moments) ----
last = d.sort_values('ts').groupby('sitting').tail(1).set_index('sitting')
E = last[last.etype.isin(['paused', 'abandoned'])].copy()
E['yret'] = (E.etype == 'paused').astype(int)
def sit_summary(D):
    g = d[d.sitting.isin(D.index)].groupby('sitting')
    return pd.DataFrame({'sit_views': g.size(), 'sit_wrong': g.n_wrong.sum(), 'sit_correct': g.n_correct.sum(),
                         'sit_engaged_min': g.engaged_ms.sum() / 60000, 'sit_subsecs': g.subsec_in_sit.max(),
                         'sit_busy_min': g.log_busy.apply(lambda s: np.expm1(s).sum() / 60)})
E = E.join(sit_summary(E))
X, fmap = design(E.reset_index(), families=fams_for('exit'))
extra = ['sit_views', 'sit_wrong', 'sit_correct', 'sit_engaged_min', 'sit_subsecs', 'sit_busy_min']
X = pd.concat([X, E[extra].reset_index(drop=True)], axis=1)
y = E.yret.values; groups = E.learner_id.values
gkf = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
pg = np.zeros(len(E)); pl = np.zeros(len(E)); pb = np.zeros(len(E))
for tr, te in gkf.split(X, y, groups):
    m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=7, min_samples_leaf=20,
                                       l2_regularization=1.0, random_state=1, early_stopping=False).fit(X.iloc[tr], y[tr])
    pg[te] = m.predict_proba(X.iloc[te])[:, 1]
    sc = StandardScaler().fit(X.iloc[tr])
    pl[te] = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X.iloc[tr]), y[tr]).predict_proba(sc.transform(X.iloc[te]))[:, 1]
    pb[te] = pd.Series(y[tr]).groupby(E.k.clip(upper=10).values[tr]).mean().reindex(E.k.clip(upper=10).values[te]).fillna(y[tr].mean()).values
def bci(y, p, B=1000):
    rng = np.random.default_rng(SEED); L = np.unique(groups); idx = pd.Series(np.arange(len(y))).groupby(groups).apply(list).to_dict(); a = []
    for _ in range(B):
        s = np.concatenate([idx[l] for l in rng.choice(L, len(L))]); 
        if len(np.unique(y[s])) > 1: a.append(auc(y[s], p[s]))
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
res['ret_vs_abandon'] = {'n': int(len(E)), 'n_return': int(y.sum()), 'n_learners': int(len(np.unique(groups))),
                         'auc_gb': auc(y, pg), 'auc_gb_ci': bci(y, pg), 'auc_lr': auc(y, pl), 'auc_lr_ci': bci(y, pl),
                         'auc_pos': auc(y, pb), 'auc_pos_ci': bci(y, pb)}
# contrasts (medians / shares) between returned and abandoned ends
def share(s): return float(np.mean(s))
C = {}
for lab, g in E.groupby('etype'):
    C[lab] = {'median_views': float(g.sit_views.median()), 'single_view': share(g.sit_views == 1),
              'median_engaged_min': float(g.sit_engaged_min.median()), 'any_wrong': share(g.sit_wrong > 0),
              'last_open': share(g.task_c == 'open'), 'last_text': share(g.task_c == 'text'),
              'first_attempt': share(g.attempt_no == 1), 'guest': share(g.account_class == 'guest_or_anonymous'),
              'public_sample': share(g.lesson_class == 'public_sample'), 'org': share(g.account_class == 'organisation_account'),
              'last_busy_gt10s': share(np.expm1(g.log_busy) > 10), 'prior_sitting': share(g.prior_sittings > 0)}
res['contrast'] = C
# Mann-Whitney / chi2 for key contrasts
from scipy.stats import mannwhitneyu, chi2_contingency
res['test_views'] = float(mannwhitneyu(E[E.yret == 1].sit_views, E[E.yret == 0].sit_views).pvalue)
res['test_engaged'] = float(mannwhitneyu(E[E.yret == 1].sit_engaged_min, E[E.yret == 0].sit_engaged_min).pvalue)
for name, col in (('guest', E.account_class == 'guest_or_anonymous'), ('public_sample', E.lesson_class == 'public_sample'),
                  ('single', E.sit_views == 1), ('prior', E.prior_sittings > 0)):
    res['test_' + name] = float(chi2_contingency(pd.crosstab(col, E.yret))[1])
# sensitivity: censored counted as abandoned (sitting-level shares)
S2 = S.copy(); S2.loc[S2.etype == 'censored', 'etype'] = 'abandoned'
res['sens_censored_as_abandoned_share'] = S2.etype.value_counts(normalize=True).to_dict()
json.dump(res, open(os.path.join(OUTD, 'rq3.json'), 'w'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
