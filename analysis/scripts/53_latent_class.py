"""E17 (plan.md): latent class logit on level 1 of E5 / E10 (continue / stop / complete).
Each class has its own STOP constant and new-section coefficient; other coefficients shared; constant class shares;
panel likelihood (one class per learner). C = 1..4 by BIC, 10 random starts each. Class profiles from posterior
class probabilities and the E16 learner traits. Writes output/latent_class_e17.json (aggregates only)."""
import sys, os, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from learner_profile import learner_profiles, e10_design, PROFILE
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 6)))
NSTART, CMAX, MINSHARE = int(os.environ.get('NSTARTS', 10)), 4, 0.05
t0 = time.time()

full = load(); L = learner_profiles(full)
d, X, choice = e10_design(full, CLEAN)
order = np.argsort(d.learner_id.values, kind='stable')
lid_codes, lid_uniq = pd.factorize(d.learner_id.values[order]); N = int(lid_codes.max() + 1); lt = torch.tensor(lid_codes)
ch = torch.tensor(choice[order])
cols = list(X.columns); jn = cols.index('new_section')
Xall = torch.tensor(X.values[order], dtype=torch.float64)
Xo = torch.cat([Xall[:, :jn], Xall[:, jn + 1:]], 1); ns = Xall[:, jn]; p = Xall.shape[1]


def unpack(th, C):
    i = 0
    def take(n):
        nonlocal i; v = th[i:i + n]; i += n; return v
    return take(p - 1), take(C), take(C), take(p), take(1)[0], take(C - 1)     # b_s, asc_s, b_ns, b_f, asc_f, pi logits


def class_seq(th, C):
    """Log-likelihood of each learner's sequence under each class: learner x C."""
    bs, asc, bns, bf, af, _ = unpack(th, C)
    Vs = (Xo @ bs)[:, None] + asc[None, :] + ns[:, None] * bns[None, :]       # rows x C
    Vf = (Xall @ bf + af)[:, None].expand_as(Vs)
    V = torch.stack([torch.zeros_like(Vs), Vs, Vf], 2)
    lp = V.gather(2, ch[:, None, None].expand(-1, C, 1)).squeeze(2) - torch.logsumexp(V, 2)
    return torch.zeros(N, C, dtype=torch.float64).index_add_(0, lt, lp)


def log_pi(th, C):
    z = torch.cat([torch.zeros(1, dtype=torch.float64), unpack(th, C)[5]]); return torch.log_softmax(z, 0)


def loglik(th, C):
    return torch.logsumexp(class_seq(th, C) + log_pi(th, C)[None, :], 1).sum()


def fit(C, init):
    th = init.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([th], lr=1, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-11, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); l = -loglik(th, C); l.backward(); return l
    for _ in range(4): opt.step(closure)
    return th.detach(), float(loglik(th.detach(), C))


n_par = lambda C: (p - 1) + 2 * C + p + 1 + (C - 1)
cnt = np.bincount(choice, minlength=3)
base = torch.zeros(n_par(1), dtype=torch.float64)
base[p - 1] = np.log(cnt[1] / cnt[0]); base[2 * p + 1] = np.log(cnt[2] / cnt[0])
th1, ll1 = fit(1, base)
b_s1, asc1, bns1, bf1, af1, _ = unpack(th1, 1)
gen = torch.Generator().manual_seed(SEED)
fits = {1: (th1, ll1)}
res = {'n_learners': N, 'n_rows': int(len(d)), 'starts': NSTART, 'by_C': {}}
for C in range(2, CMAX + 1):
    best = None
    for s in range(NSTART):
        init = torch.cat([b_s1, asc1.repeat(C) + torch.randn(C, generator=gen, dtype=torch.float64),
                          bns1.repeat(C) + 0.5 * torch.randn(C, generator=gen, dtype=torch.float64),
                          bf1, af1.reshape(1), 0.5 * torch.randn(C - 1, generator=gen, dtype=torch.float64)])
        th, ll = fit(C, init)
        if np.isfinite(ll) and (best is None or ll > best[1]): best = (th, ll)
    fits[C] = best
    print('C', C, round(best[1], 1), round(time.time() - t0), 's', flush=True)
for C, (th, ll) in fits.items():
    shares = torch.exp(log_pi(th, C)).numpy()
    res['by_C'][str(C)] = {'loglik': ll, 'n_params': n_par(C), 'bic': -2 * ll + n_par(C) * np.log(N),
                           'aic': -2 * ll + 2 * n_par(C), 'shares': sorted(map(float, shares))}
ok = [C for C in fits if min(res['by_C'][str(C)]['shares']) >= MINSHARE]
CH = min(ok, key=lambda C: res['by_C'][str(C)]['bic'])
res['chosen_C'] = CH
th, ll = fits[CH]

# ---------------- describe the chosen solution ----------------
H = torch.autograd.functional.hessian(lambda t: -loglik(t, CH), th)
cov = np.linalg.pinv(H.numpy())
bs, asc, bns, bf, af, _ = [x.numpy() for x in unpack(th, CH)]
pi = torch.exp(log_pi(th, CH)).numpy()
post = torch.softmax(class_seq(th, CH) + log_pi(th, CH)[None, :], 1).numpy()      # learner x class
o = np.argsort(asc)                                                                  # classes from low to high stop constant
ref = int(np.argmax(pi))
i_asc, i_bns = p - 1, p - 1 + CH                                                    # parameter offsets
Lc = L.reindex(lid_uniq)
with torch.no_grad():                                                                # mean P(stop) per view if all were in class c
    Vs = (Xo @ torch.tensor(bs))[:, None] + torch.tensor(asc)[None, :] + ns[:, None] * torch.tensor(bns)[None, :]
    Vf = (Xall @ torch.tensor(bf) + float(af))[:, None].expand_as(Vs)
    Pst = torch.softmax(torch.stack([torch.zeros_like(Vs), Vs, Vf], 2), 2)[..., 1].mean(0).numpy()
classes = []
for rank, c in enumerate(o):
    w = post[:, c]

    def wmean(col):
        v = Lc[col].values; m = ~np.isnan(v); return float((w[m] * v[m]).sum() / w[m].sum()) if w[m].sum() > 0 else None
    da = cov[i_asc + c, i_asc + c] + cov[i_asc + ref, i_asc + ref] - 2 * cov[i_asc + c, i_asc + ref]
    se_ns = np.sqrt(max(cov[i_bns + c, i_bns + c], 0))
    classes.append({'rank_low_to_high_stop': rank, 'share_pi': float(pi[c]), 'n_learners_posterior': float(w.sum()),
                    'n_learners_assigned': int((post.argmax(1) == c).sum()),
                    'or_stop_constant_vs_largest': [float(np.exp(asc[c] - asc[ref])),
                                                    float(np.exp(asc[c] - asc[ref] - 1.96 * np.sqrt(max(da, 0)))),
                                                    float(np.exp(asc[c] - asc[ref] + 1.96 * np.sqrt(max(da, 0))))],
                    'or_new_section': [float(np.exp(bns[c])), float(np.exp(bns[c] - 1.96 * se_ns)), float(np.exp(bns[c] + 1.96 * se_ns))],
                    'mean_p_stop_per_view_if_all_in_class': float(Pst[c]),
                    'profile': {col: wmean(col) for col in PROFILE + ['n_views', 'stop_rate', 'share_completed', 'share_paused', 'share_abandoned']},
                    'profile_z': {col: float((wmean(col) - Lc[col].mean()) / Lc[col].std()) for col in PROFILE if Lc[col].std() > 0}})
res['classes'] = classes
res['certainty_mean_max_posterior'] = float(post.max(1).mean())
res['shared_coef_stop'] = {c: float(v) for c, v in zip([c for c in cols if c != 'new_section'], bs)}
res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(os.path.join(OUTD, 'latent_class_e17.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('classes', 'shared_coef_stop')}, indent=1))
