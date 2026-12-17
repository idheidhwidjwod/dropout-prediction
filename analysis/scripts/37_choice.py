"""Leaving as a choice (plan.md, E5): nested logit at display time.
At each view k the learner continues (C) or the sitting ends at k as a pause (P), an abandonment (A) or a completion
(F); P and A share the nest STOP (parameter lambda in (0, 1]). Sittings with a censored end type are excluded.
 - Full-sample estimates with Biogeme (nested logit and the multinomial-logit reference, likelihood-ratio test).
 - The same likelihood in torch, checked against Biogeme on the full sample, used for the 5 learner-grouped folds
   (out-of-fold probabilities) and for 200 learner-cluster bootstrap refits (coefficient intervals, trade-offs).
 - Price of interpretability: AUC of the cached M1/M3/M4 predictions minus the nested logit on the same rows.
Coefficients are reported per raw unit of each variable. Aggregates only are written."""
import sys, os, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, EXPECTED, EXERCISE
B = int(os.environ.get('NBOOT') or 1000); BCOEF = int(os.environ.get('NBOOT_COEF') or 200)
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 4)))
ALTS = ['C', 'P', 'A', 'F']

full = load()
S = sitting_table(full)
ST_full = static_features(full, CLEAN)
keep = (full.etype != 'censored').values
d = full[keep].reset_index(drop=True); ST = ST_full[keep].reset_index(drop=True)
rows_in_full = np.where(keep)[0]
choice = np.where(d.end.values == 0, 0, d.etype.map({'paused': 1, 'abandoned': 2, 'completed': 3}).values).astype(int)
fl = folds(d)


def design_e5(FF):
    """Interpretable design: position, modality of k, context and the E4 momentum features (raw units)."""
    X = pd.DataFrame(index=d.index)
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
    return X


def ff_for(tr_local):
    """Fold-fit momentum features learned on training rows (positions in d), computed on the full table."""
    tr_full = rows_in_full[tr_local]
    return foldfit_features(full, S, tr_full).iloc[rows_in_full].reset_index(drop=True)


# ---------- nested logit likelihood (torch) ----------
def unpack(th, p):
    Bm = th[:3 * p].reshape(3, p); asc = th[3 * p:3 * p + 3]
    lam = torch.sigmoid(th[-1]) if th.numel() > 3 * p + 3 else torch.tensor(1.0, dtype=th.dtype)
    return Bm, asc, lam


def logprob(th, X, nested=True):
    p = X.shape[1]; Bm, asc, lam = unpack(th, p)
    if not nested: lam = torch.tensor(1.0, dtype=X.dtype)
    V = X @ Bm.T + asc                                   # columns P, A, F
    IS = torch.logsumexp(V[:, :2] / lam, 1)
    logD = torch.logsumexp(torch.stack([torch.zeros_like(IS), V[:, 2], lam * IS], 1), 1)
    lp = torch.stack([-logD, lam * IS - logD + V[:, 0] / lam - IS, lam * IS - logD + V[:, 1] / lam - IS, V[:, 2] - logD], 1)
    return lp


def fit(X, ch, nested=True, init=None, w=None):
    Xt = torch.tensor(X, dtype=torch.float64); c = torch.tensor(ch); p = X.shape[1]
    wt = torch.ones(len(ch), dtype=torch.float64) if w is None else torch.tensor(w, dtype=torch.float64)
    n_par = 3 * p + 3 + (1 if nested else 0)
    th = torch.zeros(n_par, dtype=torch.float64) if init is None else torch.tensor(init[:n_par], dtype=torch.float64).clone()
    if init is None:
        base = np.log(np.bincount(ch, minlength=4)[1:] / max(1, (ch == 0).sum()))
        th[3 * p:3 * p + 3] = torch.tensor(base)
        if nested: th[-1] = 2.0
    th.requires_grad_(True)
    opt = torch.optim.LBFGS([th], max_iter=500, tolerance_grad=1e-8, tolerance_change=1e-12, history_size=50, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        nll = -(wt * logprob(th, Xt, nested).gather(1, c[:, None]).squeeze(1)).sum()
        nll.backward(); return nll
    for _ in range(3): opt.step(closure)
    with torch.no_grad():
        ll = float((wt * logprob(th, Xt, nested).gather(1, c[:, None]).squeeze(1)).sum())
    return th.detach().numpy(), ll


def probs(th, X, nested=True):
    with torch.no_grad():
        return torch.exp(logprob(torch.tensor(th), torch.tensor(X, dtype=torch.float64), nested)).numpy()


def standardise(X, tr):
    mu = X.iloc[tr].mean(); sd = X.iloc[tr].std().replace(0, 1)
    return ((X - mu) / sd).values, mu, sd


t0 = time.time(); res = {'n_rows': int(len(d)), 'n_sittings': int(d.sitting.nunique()), 'n_learners': int(d.learner_id.nunique()),
                         'choice_counts': {a: int((choice == i).sum()) for i, a in enumerate(ALTS)}}

# ---------- full-sample fit (torch) and the Biogeme cross-check ----------
FF_all = ff_for(np.arange(len(d)))
X_raw = design_e5(FF_all); VARS = list(X_raw.columns); p = len(VARS)
Xs, mu_all, sd_all = standardise(X_raw, np.arange(len(d)))
th_nl, ll_nl = fit(Xs, choice, True)
th_mnl, ll_mnl = fit(Xs, choice, False)
ll0 = float(np.sum(np.log(np.bincount(choice, minlength=4)[choice] / len(choice))))
lam = float(1 / (1 + np.exp(-th_nl[-1])))
from scipy.stats import chi2
lr = 2 * (ll_nl - ll_mnl)
res['fit'] = {'loglik_nested': ll_nl, 'loglik_mnl': ll_mnl, 'loglik_constants_only': ll0, 'lambda': lam,
              'lr_stat': lr, 'lr_p_boundary': float(0.5 * chi2.sf(max(lr, 0), 1)),
              'rho2_nested': 1 - ll_nl / ll0, 'n_params_nested': int(len(th_nl))}
print('full-sample fit', round(time.time() - t0), 's', json.dumps(res['fit']), flush=True)

try:
    import biogeme.database as bdb, biogeme.biogeme as bio
    from biogeme.expressions import Beta, Variable
    from biogeme.models import lognested
    from biogeme.nests import OneNestForNestedLogit, NestsForNestedLogit
    cache = os.path.join(ROOT, 'cache', 'biogeme'); os.makedirs(cache, exist_ok=True); here = os.getcwd(); os.chdir(cache)
    df = pd.DataFrame(Xs, columns=VARS); df['choice'] = choice
    db = bdb.Database('e5', df)
    util = {0: 0}
    for j, a in ((1, 'P'), (2, 'A'), (3, 'F')):
        v = Beta(f'asc_{a}', 0, None, None, 0)
        for c in VARS: v = v + Beta(f'b_{c}_{a}', 0, None, None, 0) * Variable(c)
        util[j] = v
    mu_stop = Beta('mu_stop', 1.0, 1.0, 50.0, 0)          # Biogeme's nest parameter mu = 1 / lambda
    nests = NestsForNestedLogit(choice_set=[0, 1, 2, 3], tuple_of_nests=(OneNestForNestedLogit(nest_param=mu_stop, list_of_alternatives=[1, 2], name='stop'),))
    bg = bio.BIOGEME(db, lognested(util, None, nests, Variable('choice')), generate_html=False, generate_yaml=False,
                     save_iterations=False)
    bg.model_name = 'e5_nested'
    rb = bg.estimate()
    ll_bg = float(rb.final_loglikelihood); mu_bg = float(rb.get_beta_values()['mu_stop'])
    res['biogeme'] = {'loglik': ll_bg, 'lambda': 1 / mu_bg, 'mu_bound_active': bool(rb.is_bound_active('mu_stop')),
                      'loglik_diff_vs_torch': ll_bg - ll_nl, 'converged': bool(rb.algorithm_has_converged)}
    os.chdir(here)
except Exception as e:                                      # the torch fit stays the reported estimate
    res['biogeme'] = {'error': f'{type(e).__name__}: {e}'[:300]}
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
print('biogeme', json.dumps(res['biogeme']), flush=True)

# ---------- sequential logit (the lambda -> 0 limit of the nested logit; deviation logged in NOTES.md) ----------
# Level 1: continue / stop (pause or abandonment) / completion, multinomial logit.
# Level 2: among stops, abandonment vs pause, binary logit. P(P) = P(stop) (1 - q), P(A) = P(stop) q.
def mnl_logprob(th, X, K):
    p = X.shape[1]; Bm = th[:(K - 1) * p].reshape(K - 1, p); asc = th[(K - 1) * p:]
    V = torch.cat([torch.zeros(X.shape[0], 1, dtype=X.dtype), X @ Bm.T + asc], 1)
    return V - torch.logsumexp(V, 1, keepdim=True)


def fit_mnl(X, ch, K, init=None):
    Xt = torch.tensor(X, dtype=torch.float64); c = torch.tensor(ch); p = X.shape[1]
    th = torch.zeros((K - 1) * (p + 1), dtype=torch.float64) if init is None else torch.tensor(init, dtype=torch.float64).clone()
    if init is None:
        cnt = np.bincount(ch, minlength=K); th[(K - 1) * p:] = torch.tensor(np.log(cnt[1:] / cnt[0]))
    th.requires_grad_(True)
    opt = torch.optim.LBFGS([th], max_iter=500, tolerance_grad=1e-8, tolerance_change=1e-12, history_size=50, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad(); nll = -mnl_logprob(th, Xt, K).gather(1, c[:, None]).sum(); nll.backward(); return nll
    for _ in range(3): opt.step(closure)
    with torch.no_grad(): ll = float(mnl_logprob(th, Xt, K).gather(1, c[:, None]).sum())
    return th.detach().numpy(), ll


def mnl_probs(th, X, K):
    with torch.no_grad(): return torch.exp(mnl_logprob(torch.tensor(th), torch.tensor(X, dtype=torch.float64), K)).numpy()


lvl1 = np.select([choice == 0, choice == 3], [0, 2], 1)          # 0 continue, 1 stop, 2 completion
stop = np.isin(choice, [1, 2]); lvl2 = (choice[stop] == 2).astype(int)   # 1 = abandonment
th1, ll1 = fit_mnl(Xs, lvl1, 3); th2, ll2 = fit_mnl(Xs[stop], lvl2, 2)
res['sequential'] = {'loglik_level1': ll1, 'loglik_level2': ll2, 'n_stops': int(stop.sum()),
                     'loglik_total': ll1 + ll2}

# ---------- out-of-fold probabilities (same folds as the hazard models) ----------
P_oof = np.zeros((len(d), 4))
for tr, te in fl:
    Xf = design_e5(ff_for(tr)); Z, _, _ = standardise(Xf, tr)
    a1, _ = fit_mnl(Z[tr], lvl1[tr], 3, init=th1)
    trs = tr[stop[tr]]; a2, _ = fit_mnl(Z[trs], (choice[trs] == 2).astype(int), 2, init=th2)
    p1 = mnl_probs(a1, Z[te], 3); q = mnl_probs(a2, Z[te], 2)[:, 1]
    P_oof[te] = np.c_[p1[:, 0], p1[:, 1] * (1 - q), p1[:, 1] * q, p1[:, 2]]
y_end = (choice > 0).astype(int); y_ab = (choice == 2).astype(int); y_pa = (choice == 1).astype(int)
p_stop = 1 - P_oof[:, 0]
cache_end = pd.read_csv(os.path.join(DATA, f'pred_cv_end_{MODE}.csv.gz')).iloc[rows_in_full].reset_index(drop=True)
assert (cache_end.y.values == y_end).all()
cache_ab = pd.read_csv(os.path.join(DATA, f'pred_cv_abandon_{MODE}.csv.gz')); cache_pa = pd.read_csv(os.path.join(DATA, f'pred_cv_pause_{MODE}.csv.gz'))
assert len(cache_ab) == len(d) and (cache_ab.y.values == y_ab).all() and (cache_pa.y.values == y_pa).all()

rng = np.random.default_rng(SEED); L = d.learner_id.unique(); IDX = d.groupby('learner_id').indices
BOOT = [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(y, p1, p0):
    a = [auc(y[r], p1[r]) - auc(y[r], p0[r]) for r in BOOT if len(np.unique(y[r])) > 1]
    return {'d': float(auc(y, p1) - auc(y, p0)), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


res['auc'] = {'end': {'nested_logit': auc(y_end, p_stop), 'M1': auc(y_end, cache_end.M1), 'M3': auc(y_end, cache_end.M3), 'M4': auc(y_end, cache_end.M4)},
              'abandon': {'nested_logit': auc(y_ab, P_oof[:, 2]), 'M1': auc(y_ab, cache_ab.M1), 'M4': auc(y_ab, cache_ab.M4)},
              'pause': {'nested_logit': auc(y_pa, P_oof[:, 1]), 'M1': auc(y_pa, cache_pa.M1), 'M4': auc(y_pa, cache_pa.M4)}}
res['price_of_interpretability'] = {'end_M4_minus_NL': diff(y_end, cache_end.M4.values, p_stop),
                                    'end_NL_minus_M1': diff(y_end, p_stop, cache_end.M1.values),
                                    'abandon_M4_minus_NL': diff(y_ab, cache_ab.M4.values, P_oof[:, 2]),
                                    'pause_M4_minus_NL': diff(y_pa, cache_pa.M4.values, P_oof[:, 1])}
print('oof done', round(time.time() - t0), 's', json.dumps(res['auc']), flush=True)

# ---------- coefficients per raw unit (sequential form), learner-cluster bootstrap refits ----------
# STOP = level-1 utility of stopping vs continuing; ABANDON = level-2 log-odds of abandonment vs pause among stops;
# COMPLETE = level-1 utility of completing vs continuing.
def raw(a1, a2):
    b1 = a1[:2 * p].reshape(2, p) / sd_all.values[None, :]
    return {'STOP': b1[0], 'COMPLETE': b1[1], 'ABANDON': a2[:p] / sd_all.values}
pt = raw(th1, th2); boot = {k: [] for k in pt}
stop_idx = np.where(stop)[0]
for b in range(BCOEF):
    r = BOOT[b]; rs = r[stop[r]]
    a1, _ = fit_mnl(Xs[r], lvl1[r], 3, init=th1); a2, _ = fit_mnl(Xs[rs], (choice[rs] == 2).astype(int), 2, init=th2)
    for k, v in raw(a1, a2).items(): boot[k].append(v)
boot = {k: np.array(v) for k, v in boot.items()}
coefs = {}
for part in pt:
    for i, v in enumerate(VARS):
        bs = boot[part][:, i]
        coefs[f'{v}|{part}'] = {'est': float(pt[part][i]), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5))}
res['coef_raw'] = coefs
# signs of the STOP coefficients against the E4 expected direction on the hazard of ending
signs = {}
for v in VARS:
    e = EXPECTED.get(v)
    if v not in EXPECTED: continue
    c = coefs[f'{v}|STOP']
    signs[v] = 'no prediction' if e is None else 'interval spans 0' if c['lo'] <= 0 <= c['hi'] else ('agrees' if np.sign(c['est']) == e else 'opposite')
res['signs_vs_expected_stop'] = signs
# trade-offs on the STOP level: beta_x / beta_k ("weighs as much as N extra views"), when both intervals exclude 0
ik = VARS.index('k'); trade = {}
ck = coefs['k|STOP']
if not (ck['lo'] <= 0 <= ck['hi']):
    for i, v in enumerate(VARS):
        c = coefs[f'{v}|STOP']
        if v == 'k' or c['lo'] <= 0 <= c['hi']: continue
        ratio = boot['STOP'][:, i] / boot['STOP'][:, ik]
        trade[v] = {'views': float(pt['STOP'][i] / pt['STOP'][ik]), 'lo': float(np.percentile(ratio, 2.5)), 'hi': float(np.percentile(ratio, 97.5))}
res['tradeoffs_in_views'] = trade
res['variables'] = VARS; res['n_boot_coef'] = BCOEF; res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(os.path.join(OUTD, 'choice_e5.json'), 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('fit', 'biogeme', 'sequential', 'auc', 'price_of_interpretability')}, indent=1))
print(pd.DataFrame({k: v for k, v in coefs.items() if k.endswith(('|STOP', '|ABANDON'))}).T.round(3).to_string())
print(pd.Series(signs).to_string())
print(pd.DataFrame(trade).T.round(2).to_string())
