"""E13 (plan.md), follow-ups requested by the critical review.
 E13a: E12 candidate (display + momentum + item-text scalars, tuned GB) under the full protocol (CV + temporal split),
       vs paper M3 and vs momentum + tuned (same setting), paired learner bootstrap.
 E13b: paired bootstrap difference (momentum + tuned minus paper M3) per subgroup.
 E13c: bootstrap CI of the abandonment AUC difference (improved minus paper M3 / M4).
Writes output/followups_e13.json (aggregates only)."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from momentum import static_features, foldfit_features, sitting_table, MOMENTUM
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT') or 1000)
TU = json.load(open(os.path.join(OUTD, 'tuning_e6.json')))
picks = [f['best'] for f in TU['folds']]; TUNED = TU['settings'][max(set(picks), key=picks.count)]; TUNED_T = TU['temporal']['setting']


def fit_pred(d, y, Xb, S, ST, TXT, tr, te, cfg, txt):
    parts = [Xb, pd.concat([ST, foldfit_features(d, S, tr)], axis=1)[MOMENTUM]] + ([TXT] if txt else [])
    X = pd.concat(parts, axis=1).values
    return np.mean([HistGradientBoostingClassifier(**cfg, random_state=s, early_stopping=False).fit(X[tr], y[tr])
                    .predict_proba(X[te])[:, 1] for s in (1, 2, 3)], axis=0)


def boot_sets(d, rows=None):
    dd = d if rows is None else d.iloc[rows].reset_index(drop=True)
    L = dd.learner_id.unique(); IDX = dd.groupby('learner_id').indices; rng = np.random.default_rng(SEED + 3)
    return [np.concatenate([IDX[l] for l in rng.choice(L, len(L), replace=True)]) for _ in range(B)]


def diff(y, p1, p0, BOOT, m=None):
    m = np.ones(len(y), bool) if m is None else m; a = []
    for rows in BOOT:
        rows = rows[m[rows]]
        if len(np.unique(y[rows])) > 1: a.append(auc(y[rows], p1[rows]) - auc(y[rows], p0[rows]))
    return {'d': float(auc(y[m], p1[m]) - auc(y[m], p0[m])), 'lo': float(np.percentile(a, 2.5)), 'hi': float(np.percentile(a, 97.5))}


def oof(d, y, fl, args, cfg, txt):
    R = Parallel(n_jobs=NJ)(delayed(fit_pred)(d, y, *args, tr, te, cfg, txt) for tr, te in fl)
    p = np.zeros(len(d))
    for (_, te), r in zip(fl, R): p[te] = r
    return p


res = {'tuned_setting': TUNED}
# ---------------- E13a ----------------
d = load(); y = d.end.values; fl = folds(d)
args = (design(d)[0], sitting_table(d), static_features(d, CLEAN), d[FAMILIES['content_text']].astype(float).fillna(-1))
cv = pd.read_csv(os.path.join(DATA, 'pred_cv_end_display.csv.gz')); assert (cv.y.values == y).all()
p_txt, p_mom = oof(d, y, fl, args, TUNED, True), oof(d, y, fl, args, TUNED, False)
BOOT = boot_sets(d)
res['E13a'] = {'cv': {'auc_paper_M3': auc(y, cv.M3.values), 'auc_mom_tuned': auc(y, p_mom), 'auc_mom_txt_tuned': auc(y, p_txt),
                      'txt_vs_paper': diff(y, p_txt, cv.M3.values, BOOT), 'txt_vs_mom_tuned': diff(y, p_txt, p_mom, BOOT)}}
tp = pd.read_csv(os.path.join(DATA, 'pred_temporal_end_display.csv.gz'))
tr, te, _ = temporal_split(d); assert (tp.row.values == te).all(); yt = y[te]; BT = boot_sets(d, te)
t_txt = fit_pred(d, y, *args, tr, te, TUNED_T, True); t_mom = fit_pred(d, y, *args, tr, te, TUNED_T, False)
res['E13a']['temporal'] = {'auc_paper_M3': auc(yt, tp.M3.values), 'auc_mom_tuned': auc(yt, t_mom), 'auc_mom_txt_tuned': auc(yt, t_txt),
                           'txt_vs_paper': diff(yt, t_txt, tp.M3.values, BT), 'txt_vs_mom_tuned': diff(yt, t_txt, t_mom, BT)}
print('E13a', json.dumps(res['E13a']), flush=True)

# ---------------- E13b ----------------
G = {'account_class': d.account_class.astype(str).values, 'sitting': np.where(d.prior_sittings.values == 0, 'first', 'returning'),
     'lesson_type': d.lesson_type.astype(str).values, 'device': d.device.astype(str).values}
res['E13b'] = {}
for g, v in G.items():
    for lev in sorted(set(v)):
        m = v == lev
        if y[m].sum() < 50: continue
        res['E13b'][f'{g}={lev}'] = {'n_ends': int(y[m].sum()), 'improved_minus_paper': diff(y, p_mom, cv.M3.values, BOOT, m)}

# ---------------- E13c ----------------
d = d[d.etype != 'censored'].reset_index(drop=True)
ya = ((d.end == 1) & (d.etype == 'abandoned')).astype(int).values
ab = pd.read_csv(os.path.join(DATA, 'pred_cv_abandon_display.csv.gz')); assert (ab.y.values == ya).all()
args = (design(d)[0], sitting_table(d), static_features(d, CLEAN), d[FAMILIES['content_text']].astype(float).fillna(-1))
pa = oof(d, ya, folds(d), args, TUNED, False); BA = boot_sets(d)
res['E13c'] = {'auc_improved': auc(ya, pa), 'improved_minus_M3': diff(ya, pa, ab.M3.values, BA), 'improved_minus_M4': diff(ya, pa, ab.M4.values, BA)}
json.dump(res, open(os.path.join(OUTD, 'followups_e13.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
