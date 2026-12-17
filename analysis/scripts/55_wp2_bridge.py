"""E19 (plan.md): bridge between WP3 (stopping within a sitting) and WP2 (returning after it).
(a) WP3 -> WP2: add where the learner stopped (last view: progress known, progress, middleness, new section) to the
    WP2 11-feature logit, same rows / folds / bootstrap as WP2 (wp2_common.py).
(b) WP2 -> WP3: WP2's history at the start of each sitting (+ trial lesson) added to the E18d early warning at
    screen 3; and history profiles of the two E17 latent classes.
Writes output/wp2_bridge_e19.json (aggregates only)."""
import sys, os, json, time, runpy
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from wp2_common import load_features, fit_logit, add_const, cv_predict, learner_bootstrap, ci95, FEATURES as WP2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
import statsmodels.api as sm
B = int(os.environ.get('NBOOT') or 1000)
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
picks = [f['best'] for f in TU['folds']]; TUNED = TU['settings'][max(set(picks), key=picks.count)]
t0 = time.time(); res = {}
full = load(); ST = static_features(full, CLEAN)


def cal_slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); x = np.log(p / (1 - p))
    return float(sm.Logit(y, sm.add_constant(x)).fit(disp=0).params[1])


# ---------------- (a) WP3 -> WP2 ----------------
F = load_features()
last = full.assign(_row=np.arange(len(full))).sort_values('ts').groupby('sitting').tail(1).set_index('sitting')._row
rows = last.reindex(F.sitting).values
known = ST.progress_known.values[rows] > 0
WHERE = pd.DataFrame({'progress_known': ST.progress_known.values[rows],
                      'progress': np.where(known, ST.progress.values[rows], 0.0),
                      'middleness': np.where(known, ST.middleness.values[rows], 0.0),
                      'new_section': ST.new_section.values[rows].astype(float)})
FA = pd.concat([F.reset_index(drop=True), WHERE], axis=1); y = FA.y.values; g = FA.learner_id.values; fold = FA.fold.values
SETS = {'wp2_11': WP2, 'wp2_11_plus_where': WP2 + list(WHERE.columns)}
pred = {k: cv_predict(lambda tr, te, c=c: fit_logit(FA.iloc[tr][c], y[tr]).predict(add_const(FA.iloc[te][c])), fold)
        for k, c in SETS.items()}
A, D = learner_bootstrap(y, pred, g, pairs=[('wp2_11_plus_where', 'wp2_11')], n_boot=B)
_, S_ = learner_bootstrap(y, pred, g, pairs=[('wp2_11_plus_where', 'wp2_11')], n_boot=B, metric=cal_slope)
fitw = fit_logit(FA[SETS['wp2_11_plus_where']], y, g)
dd = D[('wp2_11_plus_where', 'wp2_11')]
res['a_wp3_to_wp2'] = {
    'n_ends': int(len(FA)), 'n_learners': int(FA.learner_id.nunique()), 'share_known_progress': float(known.mean()),
    'auc': {k: [float(auc(y, p)), *ci95(A[k])] for k, p in pred.items()},
    'auc_diff': {'d': float(auc(y, pred['wp2_11_plus_where']) - auc(y, pred['wp2_11'])), 'lo': ci95(dd)[0], 'hi': ci95(dd)[1]},
    'cal_slope': {k: cal_slope(y, p) for k, p in pred.items()},
    'cal_slope_diff_ci': list(ci95(S_[('wp2_11_plus_where', 'wp2_11')])),
    'coef_where': {c: {'beta': float(fitw.params[c]), 'se': float(fitw.bse[c]), 'p': float(fitw.pvalues[c]),
                       'odds_ratio': float(np.exp(fitw.params[c]))} for c in WHERE.columns}}
print('(a)', res['a_wp3_to_wp2']['auc'], res['a_wp3_to_wp2']['auc_diff'], round(time.time() - t0), 's', flush=True)

# ---------------- WP2 history at the start of every sitting (WP2 definitions) ----------------
S = pd.read_csv(os.path.join(DATA, 'sittings.csv.gz'))
S = S[S.sitting.isin(full.sitting)].copy()
for c in ('start', 'stop'): S[c] = pd.to_datetime(S[c], utc=True, format='ISO8601')
by_l = {l: s.sort_values('start') for l, s in S.groupby('learner_id')}
H = {}
for _, row in S.iterrows():
    s_all = by_l[row.learner_id]; t = row.start; past = s_all[s_all.stop < t]
    returned = any(((s_all.lesson == p.lesson) & (s_all.start > p.stop) & (s_all.start <= t)).any() for _, p in past.iterrows())
    H[row.sitting] = {'first_sitting': float(past.empty),
                      'recency': float(np.log1p(0.0 if past.empty else (t - past.stop.max()).total_seconds() / 86400)),
                      'frequency': float(np.log1p((past.start >= t - pd.Timedelta(days=7)).sum())),
                      'other_lessons': float(np.log1p(past.loc[past.lesson != row.lesson, 'lesson'].nunique())),
                      'returned_before': float(returned)}
H = pd.DataFrame.from_dict(H, orient='index')
HCOLS = list(H.columns) + ['trial_lesson']
Hrow = H.reindex(full.sitting.values).reset_index(drop=True)
Hrow['trial_lesson'] = (full.lesson_class == 'public_sample').astype(float).values
print('history', round(time.time() - t0), 's', flush=True)

# ---------------- (b) WP2 -> WP3 early warning (same rows, folds, bootstrap as E18d) ----------------
learner = full.learner_id.values; Xb = design(full)[0]; Ssit = sitting_table(full)
size = full.groupby('sitting').k.transform('size').values; etype_s = full.groupby('sitting').etype.transform('first').values
r3 = np.where((full.k.values == 3) & (size >= 3))[0]
ye = ((size[r3] <= 7) & (etype_s[r3] != 'completed')).astype(int); g3 = learner[r3]
PROF = pd.DataFrame({'org': full.account_class.eq('organisation_account'), 'edu': full.account_class.eq('education_account'),
                     'guest': full.account_class.eq('guest_or_anonymous'), 'mob': full.device.isin(['Mobile', 'Tablet']),
                     'dev_unk': full.device.eq('unknown'), 'custom': full.lesson_type.eq('custom'),
                     'prior': full.prior_sittings > 0}).astype(float)
PH = pd.concat([PROF, Hrow], axis=1).values; PROF = PROF.values
F3 = list(GroupKFold(5, shuffle=True, random_state=SEED).split(r3, ye, groups=g3))
logit = lambda C: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=C, max_iter=5000))
P = {k: np.zeros(len(r3)) for k in ('profile', 'profile_history', 'gb', 'gb_history')}
for tr3, te3 in F3:
    P['profile'][te3] = logit(1.0).fit(PROF[r3[tr3]], ye[tr3]).predict_proba(PROF[r3[te3]])[:, 1]
    P['profile_history'][te3] = logit(1.0).fit(PH[r3[tr3]], ye[tr3]).predict_proba(PH[r3[te3]])[:, 1]
    trf = np.where(np.isin(learner, np.unique(g3[tr3])))[0]
    XG = pd.concat([Xb, pd.concat([ST, foldfit_features(full, Ssit, trf)], axis=1)[MOMENTUM]], axis=1)
    XH = pd.concat([XG, Hrow], axis=1).values; XG = XG.values
    for k, X in (('gb', XG), ('gb_history', XH)):
        P[k][te3] = np.mean([HistGradientBoostingClassifier(**TUNED, random_state=s, early_stopping=False)
                             .fit(X[r3[tr3]], ye[tr3]).predict_proba(X[r3[te3]])[:, 1] for s in (1, 2, 3)], axis=0)
IDX = pd.Series(np.arange(len(r3))).groupby(g3).indices; U = list(IDX); rng = np.random.default_rng(SEED + 181)
BOOT = [np.concatenate([IDX[u] for u in rng.choice(U, len(U), replace=True)]) for _ in range(B)]
ok = [b for b in BOOT if 0 < ye[b].sum() < len(b)]


def ci_auc(p):
    a = [auc(ye[b], p[b]) for b in ok]; return [float(auc(ye, p)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def ci_diff(p1, p0):
    a = [auc(ye[b], p1[b]) - auc(ye[b], p0[b]) for b in ok]
    return {'d': float(auc(ye, p1) - auc(ye, p0)), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


res['b_wp2_to_wp3'] = {'n_sittings': int(len(r3)), 'auc': {k: ci_auc(p) for k, p in P.items()},
                       'diff_profile_history_vs_profile': ci_diff(P['profile_history'], P['profile']),
                       'diff_gb_history_vs_gb': ci_diff(P['gb_history'], P['gb']),
                       'diff_gb_history_vs_profile_history': ci_diff(P['gb_history'], P['profile_history'])}
print('(b)', res['b_wp2_to_wp3']['auc'], round(time.time() - t0), 's', flush=True)

# ---------------- history profiles of the E17 classes ----------------
LCm = runpy.run_path(os.path.join(os.path.dirname(__file__), '53_latent_class.py'), run_name='e17')
post = pd.DataFrame(LCm['post'], index=LCm['lid_uniq'])
Hs = H.join(S.set_index('sitting')[['learner_id']])
Hs['trial_lesson'] = full.groupby('sitting').lesson_class.first().reindex(Hs.index).eq('public_sample').astype(float).values
Hl = Hs.groupby('learner_id')[HCOLS].mean()
res['class_history'] = {}
for name, c in (('low_stop', int(LCm['o'][0])), ('high_stop', int(LCm['o'][-1]))):
    w = post[c]; m = Hl.reindex(w.index)
    res['class_history'][name] = {col: float((w[m[col].notna()] * m[col].dropna()).sum() / w[m[col].notna()].sum()) for col in HCOLS}
res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(os.path.join(OUTD, 'wp2_bridge_e19.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
