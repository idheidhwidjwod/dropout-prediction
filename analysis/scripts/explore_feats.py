"""Extra display-time features for the E12 search (plan.md). All use only information available when view k is shown.
 gap_features: time since the learner's previous sitting (any lesson / same lesson) that ended before this one started.
 dropoff_features: fold-fitted, shrunk end rate per lesson, per (lesson, position in subsection) and per (lesson, view
   number), learned from training rows only; training rows get inner out-of-fold values so the model does not see its own
   target through the encoding."""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from momentum import GAP

SHRINK = 20


def gap_features(d, S):
    """S: sitting_table(d) with a `lesson` column added."""
    out = pd.DataFrame(index=d.index)
    gap_any, gap_same = {}, {}
    for _, g in S.sort_values('start').groupby('learner_id'):
        starts, stops, idx, les = g.start.values, g.stop.values, g.index.values, g.lesson.values
        for i in range(len(g)):
            done = stops + GAP < starts[i]
            gap_any[idx[i]] = (starts[i] - stops[done].max()) / np.timedelta64(1, 'h') if done.any() else np.nan
            same = done & (les == les[i])
            gap_same[idx[i]] = (starts[i] - stops[same].max()) / np.timedelta64(1, 'h') if same.any() else np.nan
    ga = d.sitting.map(gap_any).astype(float); gs = d.sitting.map(gap_same).astype(float)
    out['log_gap_any'] = np.log1p(ga.fillna(0).clip(lower=0)); out['gap_any_known'] = ga.notna().astype(float)
    out['log_gap_same'] = np.log1p(gs.fillna(0).clip(lower=0)); out['gap_same_known'] = gs.notna().astype(float)
    return out


def _keys(d):
    return {'drop_lesson': d.lesson.astype(str),
            'drop_lesson_ci': d.lesson.astype(str) + '_' + d.ci.clip(upper=15).astype(str),
            'drop_lesson_k': d.lesson.astype(str) + '_' + d.k.clip(upper=20).astype(str)}


def _encode(key, y, fit_rows, apply_rows, prior):
    s = pd.DataFrame({'k': key.values[fit_rows], 'y': y[fit_rows]}).groupby('k').y.agg(['sum', 'count'])
    enc = (s['sum'] + SHRINK * prior) / (s['count'] + SHRINK)
    return pd.Series(key.values[apply_rows]).map(enc).fillna(prior).values


def dropoff_features(d, y, tr, seed):
    K = _keys(d); out = pd.DataFrame(index=d.index)
    prior = float(y[tr].mean()); te = np.setdiff1d(np.arange(len(d)), tr)
    inner = list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(tr, groups=d.learner_id.values[tr]))
    for name, key in K.items():
        col = np.full(len(d), prior)
        col[te] = _encode(key, y, tr, te, prior)
        for a, b in inner: col[tr[b]] = _encode(key, y, tr[a], tr[b], float(y[tr[a]].mean()))
        out[name] = col
    return out
