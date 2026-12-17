"""E10 (plan.md): panel mixed logit for level 1 of the E5 sequential logit (continue / stop / complete).
Same 21 variables as 37_choice.py (design copied from design_e5, full-sample fold-fit features as in its full-sample fit).
Two random coefficients drawn once per learner: the STOP constant and the new-section coefficient on STOP, each normal.
Simulated maximum likelihood in torch (R standard-normal draws per learner, fixed seed), standard errors from the
Hessian, likelihood-ratio test against the fixed-coefficient logit. Writes output/mixed_logit_e10.json (aggregates)."""
import sys, os, json, time
import numpy as np, pandas as pd, torch
from scipy.stats import chi2, norm
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, EXERCISE
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 6)))
R = int(os.environ.get('NDRAWS', 500))

full = load(); S = sitting_table(full); ST_full = static_features(full, CLEAN)
keep = (full.etype != 'censored').values
FF = foldfit_features(full, S, np.arange(len(full)))[keep].reset_index(drop=True)
d = full[keep].reset_index(drop=True); ST = ST_full[keep].reset_index(drop=True)
choice = np.where(d.end.values == 0, 0, np.where(d.etype.values == 'completed', 2, 1)).astype(int)   # C, STOP, F

X = pd.DataFrame(index=d.index)                              # = design_e5 of 37_choice.py
X['k'] = d.k.clip(upper=30); X['first_view'] = (d.k == 1).astype(float); X['ci'] = d.ci.clip(upper=30)
X['mod_text'] = (d.task_c == 'text').astype(float); X['mod_exercise'] = d.task_c.isin(EXERCISE).astype(float)
X['mod_media'] = d.task_c.isin(['multimedia', 'diagram']).astype(float)
X['guest'] = (d.account_class == 'guest_or_anonymous').astype(float); X['prior_lesson'] = (d.prior_sittings > 0).astype(float)
known = ST.progress_known.values > 0
X['fatigue_views'] = FF.fatigue_views.clip(upper=20).values
X['new_section'] = ST.new_section.values
X['progress_known'] = ST.progress_known.values
X['progress'] = np.where(known, ST.progress.values, 0); X['middleness'] = np.where(known, ST.middleness.values, 0)
X['effort_jump'] = FF.effort_jump.values
X['err_unresolved'] = ST.err_unresolved.values; X['err_resolved'] = ST.err_resolved.values
X['acc_known'] = (ST.recent_acc.values >= 0).astype(float); X['recent_acc'] = ST.recent_acc.clip(lower=0).values
X['rapid_count'] = FF.rapid_count.clip(upper=10).values
X['wait_share'] = ST.wait_share.values
X['mod_run'] = ST.mod_run.clip(upper=10).values
names = list(X.columns); p = len(names); jn = names.index('new_section')

order = np.argsort(d.learner_id.values, kind='stable')                # rows grouped by learner
Xt = torch.tensor(X.values[order], dtype=torch.float64); ch = torch.tensor(choice[order])
lid = pd.factorize(d.learner_id.values[order])[0]; N = lid.max() + 1; lt = torch.tensor(lid)
gen = torch.Generator().manual_seed(SEED)
ETA = torch.randn(N, R, 2, generator=gen, dtype=torch.float64)         # per-learner draws: STOP constant, new section
ns = Xt[:, jn]


def unpack(th):
    return th[:p], th[p], th[p + 1:2 * p + 1], th[2 * p + 1], th[2 * p + 2:2 * p + 4]   # b_stop, asc_stop, b_F, asc_F, sigma


def loglik(th, mixed=True):
    bs, a_s, bf, a_f, sg = unpack(th)
    Vs = Xt @ bs + a_s; Vf = Xt @ bf + a_f
    if not mixed:
        V = torch.stack([torch.zeros_like(Vs), Vs, Vf], 1)
        return (V.gather(1, ch[:, None]).squeeze(1) - torch.logsumexp(V, 1)).sum()
    e = ETA[lt]                                                       # rows x R x 2
    Vsr = Vs[:, None] + sg[0] * e[..., 0] + sg[1] * e[..., 1] * ns[:, None]
    Vfr = Vf[:, None].expand_as(Vsr)
    V = torch.stack([torch.zeros_like(Vsr), Vsr, Vfr], 2)
    lp = V.gather(2, ch[:, None, None].expand(-1, R, 1)).squeeze(2) - torch.logsumexp(V, 2)   # rows x R
    seq = torch.zeros(N, R, dtype=torch.float64).index_add_(0, lt, lp)                        # learner x R
    return (torch.logsumexp(seq, 1) - np.log(R)).sum()


def fit(mixed, init):
    th = init.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([th], lr=1, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-11, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); l = -loglik(th, mixed); l.backward(); return l
    for _ in range(4): opt.step(closure)
    return th.detach(), float(loglik(th.detach(), mixed))


t0 = time.time()
init = torch.zeros(2 * p + 4, dtype=torch.float64)
cnt = np.bincount(choice, minlength=3); init[p] = np.log(cnt[1] / cnt[0]); init[2 * p + 1] = np.log(cnt[2] / cnt[0])
th0, ll0 = fit(False, init)
init_m = th0.clone(); init_m[2 * p + 2:] = torch.tensor([0.5, 0.5], dtype=torch.float64)
th1, ll1 = fit(True, init_m)
print('fixed', ll0, 'mixed', ll1, round(time.time() - t0), 's', flush=True)
H = torch.autograd.functional.hessian(lambda t: -loglik(t, True), th1)
cov = torch.linalg.pinv(H).numpy(); se = np.sqrt(np.clip(np.diag(cov), 0, None))
bs, a_s, bf, a_f, sg = [x.numpy() for x in unpack(th1)]
idx_sg = [2 * p + 2, 2 * p + 3]
mu_ns, sd_ns = float(bs[jn]), float(abs(sg[1]))
lr = 2 * (ll1 - ll0)
res = {'n_rows': int(len(d)), 'n_learners': int(N), 'draws': R, 'loglik_fixed': ll0, 'loglik_mixed': ll1, 'lr_stat': lr,
       'lr_p_conservative_df2': float(chi2.sf(max(lr, 0), 2)), 'lr_negative_flag': bool(lr < 0),
       'sigma_asc_stop': [float(abs(sg[0])), float(se[idx_sg[0]])], 'sigma_new_section': [sd_ns, float(se[idx_sg[1]])],
       'mean_new_section': [mu_ns, float(se[jn])], 'asc_stop': [float(a_s), float(se[p])],
       'odds_ratio_stop_plus1sd_vs_minus1sd': float(np.exp(2 * abs(sg[0]))),
       'share_learners_new_section_positive': float(norm.cdf(mu_ns / sd_ns)) if sd_ns > 1e-6 else None,
       'fixed_new_section_stop': float(th0[jn]),
       'coef_stop': {n: [float(bs[i]), float(se[i])] for i, n in enumerate(names)},
       'runtime_s': round(time.time() - t0)}
json.dump(res, open(os.path.join(OUTD, 'mixed_logit_e10.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'coef_stop'}, indent=1))
