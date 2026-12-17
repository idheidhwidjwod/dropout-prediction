"""E18 (plan.md): course-guided checks. (b) learning curves, (c) GMM + PCA learner map, (d) early warning at screen 3,
(e) WP1 / WP2 outcomes by E17 latent class. (a) is assembled from existing outputs by the report script.
Writes output/course_checks_e18.json (aggregates only) and two binned figures in paper/figures."""
import sys, os, json, time, runpy
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from learner_profile import learner_profiles, PROFILE
from answer_history import view_submissions
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT') or 1000)
FIG = os.path.join(os.path.dirname(OUTD), '..', 'paper', 'figures')
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
DRAFT = TU['settings'][0]; picks = [f['best'] for f in TU['folds']]; TUNED = TU['settings'][max(set(picks), key=picks.count)]
t0 = time.time(); res = {}

full = load(); y = full.end.values; learner = full.learner_id.values; fl = folds(full)
Xb = design(full)[0]; S = sitting_table(full); ST = static_features(full, CLEAN)


def improved_X(tr):
    return pd.concat([Xb, pd.concat([ST, foldfit_features(full, S, tr)], axis=1)[MOMENTUM]], axis=1)


def gb(cfg, seed=1):
    return HistGradientBoostingClassifier(**cfg, random_state=seed, early_stopping=False)


# ---------------- (b) learning curves ----------------
FRACS = (0.10, 0.25, 0.50, 0.75, 1.00)


def lc_job(f, frac, kind):
    tr, te = fl[f]; rng = np.random.default_rng(SEED + 18 + f)
    U = np.unique(learner[tr]); keep = rng.choice(U, max(2, int(round(frac * len(U)))), replace=False)
    sub = tr[np.isin(learner[tr], keep)]
    X = (Xb if kind == 'paper' else improved_X(sub)).values
    m = gb(DRAFT if kind == 'paper' else TUNED).fit(X[sub], y[sub])
    return f, frac, kind, auc(y[te], m.predict_proba(X[te])[:, 1]), auc(y[sub], m.predict_proba(X[sub])[:, 1]), len(keep)


R = Parallel(n_jobs=NJ)(delayed(lc_job)(f, fr, k) for f in range(len(fl)) for fr in FRACS for k in ('paper', 'improved'))
lc = pd.DataFrame(R, columns=['fold', 'frac', 'model', 'test_auc', 'train_auc', 'n_learners'])
res['learning_curve'] = {k: {str(fr): {'test_mean': float(g.test_auc.mean()), 'test_sd': float(g.test_auc.std()),
                                       'train_mean': float(g.train_auc.mean()), 'n_learners_mean': float(g.n_learners.mean())}
                             for fr, g in gk.groupby('frac')} for k, gk in lc.groupby('model')}
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for k, col, lab in (('paper', '#9aa5b1', 'Paper model'), ('improved', '#2a78d6', '+ signals, tuned')):
    g = lc[lc.model == k].groupby('frac').agg(t=('test_auc', 'mean'), s=('test_auc', 'std'), r=('train_auc', 'mean'), n=('n_learners', 'mean'))
    ax.plot(g.n, g.t, '-o', color=col, ms=4, label=f'{lab}: test'); ax.fill_between(g.n, g.t - g.s, g.t + g.s, color=col, alpha=.15, lw=0)
    ax.plot(g.n, g.r, '--', color=col, lw=1.2, label=f'{lab}: training')
ax.set_xlabel('Training learners per fold'); ax.set_ylabel('AUC'); ax.set_title('Learning curves (5-fold CV by learner)', fontsize=10)
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig(os.path.join(FIG, 'wp3_learning_curve.pdf')); fig.savefig(os.path.join(OUTD, 'wp3_learning_curve.png'), dpi=150); plt.close(fig)
print('learning curves', round(time.time() - t0), 's', flush=True)

# ---------------- E17 latent classes (refit, posteriors kept in memory only) ----------------
LCm = runpy.run_path(os.path.join(os.path.dirname(__file__), '53_latent_class.py'), run_name='e17')
hi = int(LCm['o'][-1]); PB = pd.Series(LCm['post'][:, hi], index=LCm['lid_uniq'])      # P(high-stop class)

# ---------------- (c) GMM + PCA ----------------
L = learner_profiles(full); big = L[L.n_views >= 10]
Z = StandardScaler().fit_transform(big[PROFILE].values)
res['gmm'] = {cov: {str(k): float(GaussianMixture(k, covariance_type=cov, n_init=10, random_state=SEED).fit(Z).bic(Z))
                    for k in range(1, 7)} for cov in ('diag', 'full')}
res['gmm_best'] = {cov: int(min(v, key=v.get)) for cov, v in res['gmm'].items()}
pca = PCA(2, random_state=SEED).fit(Z); P2 = pca.transform(Z)
res['pca'] = {'explained_variance_ratio': [float(v) for v in pca.explained_variance_ratio_],
              'top_loadings': {f'PC{i + 1}': sorted(zip(PROFILE, map(float, pca.components_[i])), key=lambda t: -abs(t[1]))[:5]
                               for i in range(2)}}
pb = PB.reindex(big.index).values; ok = ~np.isnan(pb)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
hb = ax.hexbin(P2[ok, 0], P2[ok, 1], C=pb[ok], reduce_C_function=np.mean, gridsize=10, mincnt=3, cmap='Blues', vmin=0, vmax=1)
fig.colorbar(hb, ax=ax, label='P(high-stop class), mean per cell')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.0%})'); ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.0%})')
ax.set_title('Learner profiles (PCA); cells of >= 3 learners', fontsize=10); fig.tight_layout()
fig.savefig(os.path.join(FIG, 'wp3_learner_map.pdf')); fig.savefig(os.path.join(OUTD, 'wp3_learner_map.png'), dpi=150); plt.close(fig)
print('gmm/pca', res['gmm_best'], round(time.time() - t0), 's', flush=True)

# ---------------- (d) early warning at screen 3 ----------------
size = full.groupby('sitting').k.transform('size').values; etype_s = full.groupby('sitting').etype.transform('first').values
r3 = np.where((full.k.values == 3) & (size >= 3))[0]
ye = ((size[r3] <= 7) & (etype_s[r3] != 'completed')).astype(int)
g3 = learner[r3]
PROF = pd.DataFrame({'org': full.account_class.eq('organisation_account'), 'edu': full.account_class.eq('education_account'),
                     'guest': full.account_class.eq('guest_or_anonymous'), 'mob': full.device.isin(['Mobile', 'Tablet']),
                     'dev_unk': full.device.eq('unknown'), 'custom': full.lesson_type.eq('custom'),
                     'prior': full.prior_sittings > 0}).astype(float).values
F3 = list(GroupKFold(5, shuffle=True, random_state=SEED).split(r3, ye, groups=g3))
pP, pD, pG = (np.zeros(len(r3)) for _ in range(3))
logit = lambda C: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=C, max_iter=5000))
for tr3, te3 in F3:
    pP[te3] = logit(1.0).fit(PROF[r3[tr3]], ye[tr3]).predict_proba(PROF[r3[te3]])[:, 1]
    pD[te3] = logit(0.1).fit(Xb.values[r3[tr3]], ye[tr3]).predict_proba(Xb.values[r3[te3]])[:, 1]
    trf = np.where(np.isin(learner, np.unique(g3[tr3])))[0]                  # all rows of the training learners
    XG = improved_X(trf).values
    pG[te3] = np.mean([gb(TUNED, s).fit(XG[r3[tr3]], ye[tr3]).predict_proba(XG[r3[te3]])[:, 1] for s in (1, 2, 3)], axis=0)
IDX = pd.Series(np.arange(len(r3))).groupby(g3).indices; U = list(IDX); rng = np.random.default_rng(SEED + 181)
BOOT = [np.concatenate([IDX[u] for u in rng.choice(U, len(U), replace=True)]) for _ in range(B)]


def ci_auc(p):
    a = [auc(ye[b], p[b]) for b in BOOT if 0 < ye[b].sum() < len(b)]
    return [float(auc(ye, p)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def ci_diff(p1, p0):
    a = [auc(ye[b], p1[b]) - auc(ye[b], p0[b]) for b in BOOT if 0 < ye[b].sum() < len(b)]
    return {'d': float(auc(ye, p1) - auc(ye, p0)), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


def top(p, q=0.2):
    flag = p >= np.quantile(p, 1 - q); return {'recall': float(ye[flag].sum() / ye.sum()), 'precision': float(ye[flag].mean())}


pbr = PB.reindex(g3).values
flagG = pG >= np.quantile(pG, 0.8); okb = ~np.isnan(pbr)
res['early_warning'] = {'n_sittings': int(len(r3)), 'n_learners': int(len(U)), 'early_quit_rate': float(ye.mean()),
                        'auc': {'profile_logistic': ci_auc(pP), 'display_logistic': ci_auc(pD), 'improved_gb': ci_auc(pG)},
                        'diff_gb_vs_profile': ci_diff(pG, pP), 'diff_gb_vs_logistic': ci_diff(pG, pD),
                        'top20': {'profile_logistic': top(pP), 'display_logistic': top(pD), 'improved_gb': top(pG)},
                        'high_stop_class_share': {'all': float((pbr[okb] >= .5).mean()), 'flagged': float((pbr[flagG & okb] >= .5).mean())}}
print('early warning', res['early_warning']['auc'], round(time.time() - t0), 's', flush=True)

# ---------------- (e) WP1 / WP2 outcomes by latent class ----------------
V = view_submissions(full, CLEAN)
typed = pd.Series(V.chars.values > 0).groupby(full.sitting.values).any()
sit_l = full.groupby('sitting').learner_id.first()
typed_l = typed.groupby(sit_l.reindex(typed.index).values).mean()
ret_l = (L.share_paused / (L.share_paused + L.share_abandoned)).replace([np.inf], np.nan)
post = pd.DataFrame(LCm['post'], index=LCm['lid_uniq'])
res['by_class'] = {}
for name, c in (('low_stop', int(LCm['o'][0])), ('high_stop', hi)):
    w = post[c]

    def wm(s):
        s = s.reindex(w.index); m = s.notna(); return float((w[m] * s[m]).sum() / w[m].sum())
    res['by_class'][name] = {'share_sittings_with_typed_answer': wm(typed_l), 'return_rate_after_noncompleted': wm(ret_l)}
res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(os.path.join(OUTD, 'course_checks_e18.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('learning_curve', 'gmm')}, indent=1))
