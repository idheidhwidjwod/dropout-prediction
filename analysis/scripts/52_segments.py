"""E16 (plan.md): who stops easily? (a) learner traits in the E10 mixed logit, (b) posterior stop propensity per learner,
(c) k-means learner segments with per-segment outcomes and new-section / mid-lesson odds ratios, (d) can the segment be
guessed from the first sitting. Exploratory and descriptive. Writes output/segments_e16.json (aggregates only)."""
import sys, os, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, EXERCISE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 6)))
R = int(os.environ.get('NDRAWS', 500)); B = int(os.environ.get('NBOOT') or 1000); MINV, MINC = 10, 20
t0 = time.time()

# ---------------- learner profiles (whole history, descriptive) ----------------
full = load()
sit = full.groupby('sitting').agg(learner=('learner_id', 'first'), n=('k', 'size'), hour=('hour', 'first'),
                                  etype=('etype', 'first'), start=('display_ts', 'min')).reset_index()
obs = full.dwell_missing.values == 0
q10 = np.quantile(full.log_dwell.values[obs], 0.10)                      # "rushed" = below the 10th percentile of dwell


def per_learner(df):
    o = df.dwell_missing.values == 0
    return df.assign(rushed=np.where(o, (df.log_dwell.values < q10).astype(float), np.nan),
                     dwell_obs=np.where(o, df.log_dwell.values, np.nan), retry=(df.n_retry > 0).astype(float),
                     question=(df.n_question > 0).astype(float),
                     custom=(df.lesson_type == 'custom').astype(float)).groupby('learner_id')


g = per_learner(full)
L = pd.DataFrame({
    'n_views': g.size(), 'stop_rate': g.end.mean(),
    'organisation': g.account_class.first().eq('organisation_account').astype(float),
    'education': g.account_class.first().eq('education_account').astype(float),
    'guest': g.account_class.first().eq('guest_or_anonymous').astype(float),
    'mobile_tablet': g.device.first().isin(['Mobile', 'Tablet']).astype(float),
    'device_unknown': g.device.first().eq('unknown').astype(float),
    'custom_lesson': g.custom.mean(),
    'log_sittings': np.log(sit.groupby('learner').size()),
    'log_views_per_sitting': np.log(sit.groupby('learner').n.median()),
    'accuracy': g.n_correct.sum() / (g.n_correct.sum() + g.n_wrong.sum()).replace(0, np.nan),
    'pace_log_dwell': g.dwell_obs.median(),
    'evening_share': sit.assign(ev=((sit.hour >= 18) | (sit.hour < 6)).astype(float)).groupby('learner').ev.mean(),
    'rushed_share': g.rushed.mean(), 'retry_rate': g.retry.mean(), 'question_rate': g.question.mean(),
    'video_share': g.video_seen.mean()})
L['accuracy_known'] = L.accuracy.notna().astype(float)
for c in ('accuracy', 'pace_log_dwell', 'rushed_share'): L[c] = L[c].fillna(L[c].mean())
ends = sit[sit.etype != 'censored'].groupby('learner').etype.value_counts(normalize=True).unstack(fill_value=0)
for e in ('completed', 'paused', 'abandoned'): L['share_' + e] = ends[e].reindex(L.index) if e in ends else np.nan
COV = ['organisation', 'education', 'guest', 'mobile_tablet', 'device_unknown', 'custom_lesson', 'log_sittings',
       'log_views_per_sitting', 'accuracy', 'accuracy_known', 'pace_log_dwell', 'evening_share']
PROFILE = COV + ['rushed_share', 'retry_rate', 'question_rate', 'video_share']

# ---------------- (c) segments: k-means on learners with >= MINV views ----------------
big = L[L.n_views >= MINV].copy()
Z = StandardScaler().fit_transform(big[PROFILE].values)
sil, labs = {}, {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Z)
    sil[k] = float(silhouette_score(Z, km.labels_)); labs[k] = km.labels_
ok = [k for k in sil if np.bincount(labs[k]).min() >= MINC]
K = max(ok, key=lambda k: sil[k]) if ok else 2
big['segment'] = labs[K]
L['segment'] = big.segment.reindex(L.index)                              # NaN for learners with < MINV views
print('segments', K, sil, np.bincount(labs[K]), round(time.time() - t0), 's', flush=True)

# ---------------- mixed logit with the E10 design ----------------
S = sitting_table(full); ST_full = static_features(full, CLEAN)
keep = (full.etype != 'censored').values
FF = foldfit_features(full, S, np.arange(len(full)))[keep].reset_index(drop=True)
d = full[keep].reset_index(drop=True); ST = ST_full[keep].reset_index(drop=True)
choice = np.where(d.end.values == 0, 0, np.where(d.etype.values == 'completed', 2, 1)).astype(int)
X = pd.DataFrame(index=d.index)
X['k'] = d.k.clip(upper=30); X['first_view'] = (d.k == 1).astype(float); X['ci'] = d.ci.clip(upper=30)
X['mod_text'] = (d.task_c == 'text').astype(float); X['mod_exercise'] = d.task_c.isin(EXERCISE).astype(float)
X['mod_media'] = d.task_c.isin(['multimedia', 'diagram']).astype(float)
X['guest'] = (d.account_class == 'guest_or_anonymous').astype(float); X['prior_lesson'] = (d.prior_sittings > 0).astype(float)
known = ST.progress_known.values > 0
X['fatigue_views'] = FF.fatigue_views.clip(upper=20).values; X['new_section'] = ST.new_section.values
X['progress_known'] = ST.progress_known.values
X['progress'] = np.where(known, ST.progress.values, 0); X['middleness'] = np.where(known, ST.middleness.values, 0)
X['effort_jump'] = FF.effort_jump.values
X['err_unresolved'] = ST.err_unresolved.values; X['err_resolved'] = ST.err_resolved.values
X['acc_known'] = (ST.recent_acc.values >= 0).astype(float); X['recent_acc'] = ST.recent_acc.clip(lower=0).values
X['rapid_count'] = FF.rapid_count.clip(upper=10).values; X['wait_share'] = ST.wait_share.values
X['mod_run'] = ST.mod_run.clip(upper=10).values
order = np.argsort(d.learner_id.values, kind='stable')
lid_codes, lid_uniq = pd.factorize(d.learner_id.values[order]); N = lid_codes.max() + 1; lt = torch.tensor(lid_codes)
ch = torch.tensor(choice[order])
ETA = torch.randn(N, R, 2, generator=torch.Generator().manual_seed(SEED), dtype=torch.float64)


def mixed_fit(Xdf):
    Xt = torch.tensor(Xdf.values[order], dtype=torch.float64); p = Xt.shape[1]
    ns = Xt[:, list(Xdf.columns).index('new_section')]

    def unpack(th): return th[:p], th[p], th[p + 1:2 * p + 1], th[2 * p + 1], th[2 * p + 2:2 * p + 4]

    def seqll(th, mixed=True):
        bs, a_s, bf, a_f, sg = unpack(th); Vs = Xt @ bs + a_s; Vf = Xt @ bf + a_f
        if not mixed:
            V = torch.stack([torch.zeros_like(Vs), Vs, Vf], 1)
            return (V.gather(1, ch[:, None]).squeeze(1) - torch.logsumexp(V, 1)).sum()
        e = ETA[lt]; Vsr = Vs[:, None] + sg[0] * e[..., 0] + sg[1] * e[..., 1] * ns[:, None]
        V = torch.stack([torch.zeros_like(Vsr), Vsr, Vf[:, None].expand_as(Vsr)], 2)
        lp = V.gather(2, ch[:, None, None].expand(-1, R, 1)).squeeze(2) - torch.logsumexp(V, 2)
        return torch.zeros(N, R, dtype=torch.float64).index_add_(0, lt, lp)         # learner x draw

    simll = lambda t: (torch.logsumexp(seqll(t), 1) - np.log(R)).sum()

    def fit(mixed, init):
        th = init.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([th], lr=1, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-11, line_search_fn='strong_wolfe')
        f = simll if mixed else (lambda t: seqll(t, False))
        def closure():
            opt.zero_grad(); l = -f(th); l.backward(); return l
        for _ in range(4): opt.step(closure)
        return th.detach(), float(f(th.detach()))

    init = torch.zeros(2 * p + 4, dtype=torch.float64); cnt = np.bincount(choice, minlength=3)
    init[p] = np.log(cnt[1] / cnt[0]); init[2 * p + 1] = np.log(cnt[2] / cnt[0])
    th0, _ = fit(False, init); init = th0.clone(); init[2 * p + 2:] = torch.tensor([0.5, 0.5], dtype=torch.float64)
    th, ll = fit(True, init)
    bs, _, _, _, sg = unpack(th)
    H = torch.autograd.functional.hessian(lambda t: -simll(t), th)
    se = np.sqrt(np.clip(np.diag(torch.linalg.pinv(H).numpy()), 0, None))
    w = torch.softmax(seqll(th), 1)                                            # posterior weight of each draw
    post = (w * ETA[..., 0]).sum(1).numpy() * float(abs(sg[0]))               # posterior mean of the random STOP constant
    return {'loglik': ll, 'sigma_stop': [float(abs(sg[0])), float(se[2 * p + 2])], 'or_pm1sd': float(np.exp(2 * abs(sg[0]))),
            'coef_stop': {c: [float(bs[i]), float(se[i])] for i, c in enumerate(Xdf.columns)}}, post


res = {'n_learners': int(len(L)), 'n_learners_segmented': int(len(big)), 'min_views_segment': MINV,
       'rushed_threshold_log_dwell_q10': float(q10), 'silhouette': sil, 'k': int(K)}
Zc = (L[COV] - L[COV].mean()) / L[COV].std()
Xa = pd.concat([X, Zc.reindex(d.learner_id.values).reset_index(drop=True).add_prefix('L_')], axis=1)
seg = L.segment.reindex(d.learner_id.values).values
segd = pd.DataFrame({f'S_{s}': (seg == s).astype(float) for s in range(1, K)})   # reference: segment 0
segd['S_unsegmented'] = np.isnan(seg).astype(float)
Xs = pd.concat([X, segd], axis=1)
res['mixed'] = {}
Xn = Xa.drop(columns=['L_log_views_per_sitting'])          # D12: without the trait that restates the outcome
for name, Xdf in (('base', X), ('plus_learner_traits', Xa), ('plus_traits_without_sitting_length', Xn), ('plus_segments', Xs)):
    r, post = mixed_fit(Xdf); res['mixed'][name] = r
    if name == 'base': POST = pd.Series(post, index=lid_uniq)
    print(name, r['or_pm1sd'], round(time.time() - t0), 's', flush=True)
base_s = res['mixed']['base']['sigma_stop'][0]
for name in ('plus_learner_traits', 'plus_traits_without_sitting_length', 'plus_segments'):
    res['mixed'][name]['share_of_variance_explained'] = float(1 - res['mixed'][name]['sigma_stop'][0] ** 2 / base_s ** 2)
L['propensity'] = POST.reindex(L.index); big['propensity'] = L.propensity.reindex(big.index)

# ---------------- (b) propensity vs traits ----------------
fl = L[L.propensity.notna()]
res['propensity'] = {'sd_all': float(fl.propensity.std()), 'sd_ge10_views': float(fl[fl.n_views >= MINV].propensity.std()),
                     'corr_with_traits': {c: float(np.corrcoef(fl[c], fl.propensity)[0, 1]) for c in PROFILE if fl[c].std() > 0}}

# ---------------- (c) segment description ----------------
rows = full.assign(segment=L.segment.reindex(full.learner_id.values).values)
Xi = X.assign(learner=d.learner_id.values, segment=seg, choice=choice)
rng = np.random.default_rng(SEED + 16); desc = {}
for sgm in range(K):
    lm = big[big.segment == sgm]
    out = {'n_learners': int(len(lm)), 'share_of_segmented': float(len(lm) / len(big)),
           'profile_mean': {c: float(lm[c].mean()) for c in PROFILE},
           'profile_z': {c: float((lm[c].mean() - big[c].mean()) / big[c].std()) for c in PROFILE if big[c].std() > 0},
           'stop_rate_per_view': float(rows[rows.segment == sgm].end.mean()), 'n_views': int((rows.segment == sgm).sum()),
           'share_sittings': {e: float(lm['share_' + e].mean()) for e in ('completed', 'paused', 'abandoned')},
           'propensity_mean': float(lm.propensity.mean()), 'propensity_or_vs_average': float(np.exp(lm.propensity.mean()))}
    sub = Xi[(Xi.segment == sgm) & (Xi.choice != 2)].reset_index(drop=True)      # STOP vs continue
    yb = (sub.choice.values == 1).astype(int); F = sub[['new_section', 'middleness', 'progress_known', 'first_view', 'k']].values

    def fitor(r_):
        m = LogisticRegression(C=1e4, max_iter=2000).fit(F[r_], yb[r_]); return np.exp(m.coef_[0][:2])
    est = fitor(np.arange(len(sub))); IDX = sub.groupby('learner').indices; U = list(IDX); bs = []
    for _ in range(B):
        r_ = np.concatenate([IDX[u] for u in rng.choice(U, len(U), replace=True)])
        if 0 < yb[r_].sum() < len(r_): bs.append(fitor(r_))
    bs = np.array(bs)
    for j, nm in enumerate(('or_new_section', 'or_middleness')):
        out[nm] = [float(est[j]), float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))]
    desc[str(sgm)] = out
res['segments'] = desc
print('described', round(time.time() - t0), 's', flush=True)

# ---------------- (d) guess the segment from the first sitting ----------------
fs = sit.sort_values('start').groupby('learner').sitting.first()
g1 = per_learner(full[full.sitting.isin(fs.values) & full.learner_id.isin(big.index)])
A1 = big[['organisation', 'education', 'guest', 'mobile_tablet', 'device_unknown']].copy()
A1['custom'] = g1.custom.mean(); A1['log_views'] = np.log(g1.size())
A1['accuracy'] = g1.n_correct.sum() / (g1.n_correct.sum() + g1.n_wrong.sum()).replace(0, np.nan)
A1['accuracy_known'] = A1.accuracy.notna().astype(float)
A1['pace'] = g1.dwell_obs.median(); A1['rushed'] = g1.rushed.mean(); A1['retry'] = g1.retry.mean()
A1['question'] = g1.question.mean(); A1['video'] = g1.video_seen.mean()
A1['evening'] = ((g1.hour.first() >= 18) | (g1.hour.first() < 6)).astype(float)
A1 = A1.fillna(A1.mean()); yy = big.segment.reindex(A1.index).values.astype(int)
pred = np.zeros(len(A1), int)
for tr, te in KFold(5, shuffle=True, random_state=SEED).split(A1):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(A1.values[tr], yy[tr]); pred[te] = m.predict(A1.values[te])
res['first_sitting_classifier'] = {'accuracy': float((pred == yy).mean()), 'balanced_accuracy': float(balanced_accuracy_score(yy, pred)),
                                   'majority_baseline': float((yy == np.bincount(yy).argmax()).mean()), 'n': int(len(yy)),
                                   'note': 'the first sitting is part of the profile used to build the segments: optimistic'}
res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(os.path.join(OUTD, 'segments_e16.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('segments', 'mixed')}, indent=1))
