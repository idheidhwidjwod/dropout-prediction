"""E15 (plan.md): meaning of the previous typed answer (WP1 Azure embeddings, outside the repo), at display time.
Improved E8 model + 16 PCA numbers of the last earlier answer (+ views since it) vs improved, vs shuffled control, vs
paper M3. CV + temporal split, paired learner bootstrap. Writes output/prev_answer_e15.json (aggregates only)."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from answer_history import _t
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT') or 1000); K = 16
EDIR = os.environ['ANSWER_EMB_DIR']
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
COLS = [f'pa{j}' for j in range(K)] + ['pa_since']

d = load(); y = d.end.values; fl = folds(d); n = len(d)
E = np.load(os.path.join(EDIR, 'embeddings.npy'), allow_pickle=False)
V = pd.read_csv(os.path.join(EDIR, 'views.csv'), usecols=['row', 'sitting', 'k', 't_submit_s'])
assert (V.row.values == np.arange(len(E))).all()
key = dict(zip(zip(V.sitting.astype(str), V.k.astype(int)), zip(V.row, V.t_submit_s)))
disp = np.array([_t(x) for x in d['display_ts'].values], dtype='datetime64[ns]')
erow = np.full(n, -1); esub = np.full(n, np.datetime64('NaT', 'ns'))       # this view's embedding row and submit time
for i, (s, k) in enumerate(zip(d.sitting.astype(str), d.k.astype(int))):
    r = key.get((s, k))
    if r is not None and not np.isnan(r[1]) and not np.isnat(disp[i]):
        erow[i] = r[0]; esub[i] = disp[i] + np.timedelta64(int(r[1] * 1000), 'ms')
prev = np.full(n, -1); since = np.zeros(n)                                  # last earlier answer known at display
order = d[['sitting', 'k']].assign(_i=np.arange(n)).sort_values(['sitting', 'k'])
for _, g in order.groupby('sitting', sort=False):
    idx = g._i.values
    for p in range(1, len(idx)):
        for q in range(p - 1, -1, -1):
            j = idx[q]
            if erow[j] >= 0 and (np.isnat(disp[idx[p]]) or esub[j] < disp[idx[p]]):
                prev[idx[p]] = erow[j]; since[idx[p]] = p - q; break
has_prev = prev >= 0
perm = np.random.default_rng(SEED + 15).permutation(len(E)); E_sh = E[perm]


def feats(tr, Em):
    rows = np.unique(erow[tr][erow[tr] >= 0])
    Z = PCA(n_components=K, random_state=SEED).fit(Em[rows]).transform(Em)
    F = np.zeros((n, K + 1)); F[has_prev, :K] = Z[prev[has_prev]]; F[:, K] = since
    return pd.DataFrame(F, index=d.index, columns=COLS)


def fit_pred(tr, te, cfg, Em):
    parts = [Xb, pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]] + ([feats(tr, Em)] if Em is not None else [])
    X = pd.concat(parts, axis=1).values
    return np.mean([HistGradientBoostingClassifier(**cfg, random_state=s, early_stopping=False).fit(X[tr], y[tr])
                    .predict_proba(X[te])[:, 1] for s in (1, 2, 3)], axis=0)


def boot_sets(rows=None):
    dd = d if rows is None else d.iloc[rows].reset_index(drop=True)
    L = dd.learner_id.unique(); IDX = dd.groupby('learner_id').indices; rng = np.random.default_rng(SEED + 5)
    return [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(yy, p1, p0, BOOT, m=None):
    m = np.ones(len(yy), bool) if m is None else m; a = []
    for r in BOOT:
        r = r[m[r]]
        if len(np.unique(yy[r])) > 1: a.append(auc(yy[r], p1[r]) - auc(yy[r], p0[r]))
    return {'d': float(auc(yy[m], p1[m]) - auc(yy[m], p0[m])), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


Xb, S, ST = design(d)[0], sitting_table(d), static_features(d, CLEAN)
res = {'n_embedded_views_joined': int((erow >= 0).sum()), 'n_views_with_prev_answer': int(has_prev.sum()),
       'n_ends_with_prev_answer': int(y[has_prev].sum())}
print(res, flush=True)


def oof(Em):
    R = Parallel(n_jobs=NJ)(delayed(fit_pred)(tr, te, TU['settings'][TU['folds'][f]['best']], Em) for f, (tr, te) in enumerate(fl))
    p = np.zeros(n)
    for (_, te), r in zip(fl, R): p[te] = r
    return p


cv = pd.read_csv(os.path.join(DATA, 'pred_cv_end_display.csv.gz')); assert (cv.y.values == y).all()
p_imp, p_pa, p_sh = oof(None), oof(E), oof(E_sh); BOOT = boot_sets()
res['cv'] = {'auc_paper_M3': auc(y, cv.M3.values), 'auc_improved': auc(y, p_imp), 'auc_improved_pa': auc(y, p_pa),
             'auc_improved_shuffled': auc(y, p_sh),
             'pa_vs_improved': diff(y, p_pa, p_imp, BOOT), 'pa_vs_shuffled': diff(y, p_pa, p_sh, BOOT),
             'pa_vs_paper': diff(y, p_pa, cv.M3.values, BOOT),
             'with_prev_answer': {'pa_vs_improved': diff(y, p_pa, p_imp, BOOT, has_prev), 'pa_vs_shuffled': diff(y, p_pa, p_sh, BOOT, has_prev)}}
print('cv', json.dumps(res['cv']), flush=True)

tp = pd.read_csv(os.path.join(DATA, 'pred_temporal_end_display.csv.gz'))
tr, te, _ = temporal_split(d); assert (tp.row.values == te).all(); yt = y[te]; BT = boot_sets(te)
cfg = TU['temporal']['setting']
t_imp, t_pa, t_sh = (fit_pred(tr, te, cfg, Em) for Em in (None, E, E_sh))
res['temporal'] = {'auc_paper_M3': auc(yt, tp.M3.values), 'auc_improved': auc(yt, t_imp), 'auc_improved_pa': auc(yt, t_pa),
                   'pa_vs_improved': diff(yt, t_pa, t_imp, BT), 'pa_vs_shuffled': diff(yt, t_pa, t_sh, BT),
                   'pa_vs_paper': diff(yt, t_pa, tp.M3.values, BT)}
print('temporal', json.dumps(res['temporal']), flush=True)
json.dump(res, open(os.path.join(OUTD, 'prev_answer_e15.json'), 'w'), indent=1)
