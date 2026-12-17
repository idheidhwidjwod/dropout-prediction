"""Psychological momentum features for the display-time hazard model (plan.md, E4) and the nested logit (E5).

Every feature of view k uses only the item about to be shown and views 1..k-1 of the sitting, plus sittings of the same
learner that ended before this sitting started. Two kinds:
  static_features(d)      fold-independent (monotony, fatigue inputs, stopping points, error state, waiting)
  foldfit_features(d, S, tr)  statistics learned on the training rows `tr` only (expected dwell per cell, population
                          sitting norms), then applied to all rows: effort jump, rapid responses, fatigue ratios.
MECH maps each psychological mechanism to its columns, for grouped permutation importance and leave-one-out refits.
"""
import os, json, glob
import numpy as np, pandas as pd

PASSIVE = {'text', 'multimedia', 'diagram'}
EXERCISE = {'interactive', 'open', 'fill', 'quiz'}
HALF_LIFE = 3.0                       # graded views, for the recent-accuracy average (E2m)
GAP = np.timedelta64(int(os.environ.get('GAP_MIN', 30)), 'm')   # sitting gap of 00_build.py
SHRINK = 3.0                          # pseudo-sittings pulling a learner's own norm towards the population (B1)


def _lesson_structure(data_dir):
    """lesson code -> list of subsection counts per section, from the official lesson files (known before the lesson)."""
    out = {}
    for f in glob.glob(os.path.join(data_dir, 'content', 'skills', '**', '*.json'), recursive=True):
        j = json.load(open(f, encoding='utf-8'))
        if j.get('lesson_code') and isinstance(j.get('curriculum'), list):
            out[j['lesson_code']] = [len(s.get('subsections', []) or []) for s in j['curriculum']]
    return out


def _run_length(same):
    """Length of the run of consecutive True values ending at each position (0 where False)."""
    r = np.zeros(len(same)); cur = 0
    for i, s in enumerate(same):
        cur = cur + 1 if s else 0
        r[i] = cur
    return r


def static_features(d, data_dir):
    """Fold-independent momentum features, index aligned with d (d must hold one sitting's rows in view order)."""
    d = d.sort_values(['sitting', 'k'])
    f = pd.DataFrame(index=d.index)
    g = d.groupby('sitting', sort=False)
    new_sit = (d.sitting != d.sitting.shift()).values

    # A1/A2 monotony and novelty: runs of the logged modality of k, including k
    same = (d.task_c == d.task_c.shift()).values & ~new_sit
    f['mod_run'] = _run_length(np.where(new_sit, False, same)) + 1
    passive = d.task_c.isin(PASSIVE).values
    pr = np.zeros(len(d)); cur = 0
    for i in range(len(d)):
        cur = 0 if new_sit[i] else cur
        cur = cur + 1 if passive[i] else 0
        pr[i] = cur
    f['passive_run'] = pr
    f['mod_first'] = (~d.duplicated(['sitting', 'task_c'])).astype(float).values

    # B2 attention trend: OLS slope of log dwell over views 1..k-1 (k >= 4)
    slope = np.zeros(len(d))
    for idx in g.indices.values():
        y = d.log_dwell.values[idx]; obs = d.dwell_missing.values[idx] == 0     # missing dwell is not a 0-second dwell
        for j in range(3, len(idx)):
            x = np.arange(j)[obs[:j]]
            if len(x) >= 3: slope[idx[j]] = np.polyfit(x, y[:j][obs[:j]], 1)[0]
    f['dwell_slope'] = slope
    f['dwell_slope_ok'] = (d.k.values >= 4).astype(float)

    # C1/C2 stopping points and progress, from the view's production round and the official lesson structure
    gen = pd.read_csv(os.path.join(data_dir, 'prod', 'generations.csv'), usecols=['generation', 'section_order', 'subsection_order'])
    rnd = pd.read_csv(os.path.join(data_dir, 'prod', 'rounds.csv'), usecols=['round', 'generation'])
    pos = d[['round']].merge(rnd, on='round', how='left').merge(gen, on='generation', how='left')
    sec = pd.Series(pos.section_order.values, index=d.index)
    sub = pd.Series(pos.subsection_order.values, index=d.index)
    prev_sec = sec.groupby(d.sitting).shift()
    f['sec_known'] = sec.notna().astype(float)
    f['new_section'] = ((sec != prev_sec) & sec.notna() & prev_sec.notna()).astype(float)
    struct = _lesson_structure(data_dir)
    sub0 = sub.min() if sub.notna().any() else 0          # subsection order may start at 0 or 1
    prog = np.full(len(d), -1.0)
    for i, (les, s, u) in enumerate(zip(d.lesson.values, sec.values, sub.values)):
        st = struct.get(les)
        if st and not np.isnan(s) and not np.isnan(u) and int(s) < len(st) and sum(st):
            done = sum(st[:int(s)]) + (u - sub0) + 1
            prog[i] = float(np.clip(done / sum(st), 0, 1))
    f['progress'] = prog
    f['progress_known'] = (prog >= 0).astype(float)
    f['middleness'] = np.where(prog >= 0, 0.5 - np.abs(prog - 0.5), -1.0)

    # D2 reading load of k's item (existing learner-visible text scalars of the matched round)
    f['item_lix'] = d.text_lix.values
    f['item_words'] = d.log_text_words.values

    # E1m/E2m/E3m error state of the last graded view before k, recent accuracy, wrong answers in this subsection
    graded = ((d.n_correct + d.n_wrong) > 0).values
    resolved = graded & (d.first_wrong > 0).values & (d.n_correct > 0).values
    unresolved = graded & (d.n_correct == 0).values
    ok_first = graded & (d.n_correct > 0).values & (d.first_wrong == 0).values
    pending = (d.n_pending > 0).values & ~graded
    state = np.full(len(d), 'none', dtype=object)
    ewacc = np.full(len(d), -1.0)
    a = 1 - 0.5 ** (1 / HALF_LIFE)
    cur_state, cur_acc = 'none', None
    for i in range(len(d)):
        if new_sit[i]: cur_state, cur_acc = 'none', None
        state[i] = cur_state; ewacc[i] = -1.0 if cur_acc is None else cur_acc      # through view k-1
        if graded[i]:
            cur_state = 'resolved' if resolved[i] else 'unresolved' if unresolved[i] else 'ok_first' if ok_first[i] else 'graded'
            hit = float(d.n_correct.values[i] > 0)
            cur_acc = hit if cur_acc is None else (1 - a) * cur_acc + a * hit
        elif pending[i]:
            cur_state = 'pending'
    for s in ('unresolved', 'resolved', 'ok_first', 'pending'):
        f['err_' + s] = (state == s).astype(float)
    f['recent_acc'] = ewacc
    wrong_sub = d.groupby(['sitting', 'subsec_in_sit']).n_wrong.cumsum() - d.n_wrong
    f['wrong_in_sub'] = wrong_sub.values
    f['exercise_after_unresolved'] = (d.task_c.isin(EXERCISE).values & (state == 'unresolved')).astype(float)

    # G1 waiting: generation waits of views 1..k-1 (seconds), total, maximum, and share of elapsed time
    cumw = g.log_busy.transform(lambda s: np.expm1(s.clip(lower=0)).cumsum().shift(1)).fillna(0).values
    maxw = g.log_busy.transform(lambda s: np.expm1(s.clip(lower=0)).cummax().shift(1)).fillna(0).values
    f['wait_total'] = np.log1p(cumw)
    f['wait_max'] = np.log1p(maxw)
    secs = d.elapsed_min.values * 60
    f['wait_share'] = np.divide(cumw, secs, out=np.zeros(len(d)), where=secs > 0).clip(0, 1)
    return f.sort_index()


def sitting_table(d):
    """One row per sitting: learner, start (first display), stop (last exit), views, duration in minutes."""
    shown = pd.to_datetime(d.display_ts, utc=True, format='ISO8601')
    s = d.assign(shown=shown).groupby('sitting').agg(learner_id=('learner_id', 'first'), start=('shown', 'min'),
                                                     stop=('ts', 'max'), n_views=('k', 'max'))
    s['dur_min'] = (s.stop - s.start).dt.total_seconds() / 60
    return s


def _cell(d, fit_mask=None):
    """Expected-effort cell of a view: logged modality x item-length tercile (unmatched items form their own level).
    Tercile cuts are learned on the rows of `fit_mask` (training rows) when given."""
    L = d.log_item_len.values
    q = np.full(len(d), 'unk', dtype=object)
    known = L >= 0
    ref = known if fit_mask is None else known & fit_mask
    if ref.any():
        cuts = np.quantile(L[ref], [1 / 3, 2 / 3])
        q[known] = np.where(L[known] <= cuts[0], 's', np.where(L[known] <= cuts[1], 'm', 'l'))
    return pd.Series(d.task_c.values.astype(str), index=d.index) + '_' + q


def foldfit_features(d, S, tr):
    """Momentum features whose reference values are learned on the training rows `tr` (positions in d) only."""
    f = pd.DataFrame(index=d.index)
    trm = np.zeros(len(d), bool); trm[tr] = True
    cell = _cell(d, trm)
    # expected log dwell per cell, from training views that are not the last view of their sitting (dwell observed)
    fit = trm & (d.end.values == 0) & (d.dwell_missing.values == 0)
    mu = pd.Series(d.log_dwell.values[fit]).groupby(cell.values[fit]).median()
    glob_mu = float(np.median(d.log_dwell.values[fit]))
    exp_cost = cell.map(mu).fillna(glob_mu).values
    resid = np.where(d.dwell_missing.values == 1, np.nan, d.log_dwell.values - exp_cost)   # missing dwell: no residual
    sd = float(np.std(resid[fit]))
    order = d.sort_values(['sitting', 'k']).index
    rr = pd.Series(resid, index=d.index).loc[order]
    ec = pd.Series(exp_cost, index=d.index).loc[order]
    sit = d.sitting.loc[order].values
    prev_r = rr.groupby(sit).shift(1)
    rapid = (rr < -sd).astype(float)
    f.loc[order, 'prev_dwell_resid'] = prev_r.fillna(0).values
    f.loc[order, 'prev_rapid'] = (prev_r < -sd).astype(float).values
    f.loc[order, 'rapid_count'] = (rapid.groupby(sit).cumsum() - rapid).values
    mean_prev = ec.groupby(sit).transform(lambda s: s.expanding().mean().shift(1))
    f.loc[order, 'effort_jump'] = (ec - mean_prev).fillna(0).values
    # B1 fatigue relative to the learner's usual sitting (sittings that ended before this one started)
    tr_sit = S.index.isin(d.sitting.values[tr])
    pop_v, pop_t = float(S.n_views[tr_sit].median()), float(S.dur_min[tr_sit].median())
    nv, nt, npri = {}, {}, {}
    for lid, x in S.sort_values('start').groupby('learner_id'):
        starts, stops = x.start.values, x.stop.values
        for j, sid in enumerate(x.index):
            prior = stops + GAP < starts[j]          # ended, and no longer resumable within the sitting gap
            n = int(prior.sum()); npri[sid] = n
            mv = float(np.median(x.n_views.values[prior])) if n else pop_v
            mt = float(np.median(x.dur_min.values[prior])) if n else pop_t
            nv[sid] = (n * mv + SHRINK * pop_v) / (n + SHRINK); nt[sid] = (n * mt + SHRINK * pop_t) / (n + SHRINK)
    f['fatigue_views'] = d.k.values / d.sitting.map(nv).values
    f['fatigue_time'] = d.elapsed_min.values / (d.sitting.map(nt).values + 0.5)
    f['prior_sittings_all'] = np.log1p(d.sitting.map(npri).values)
    f['effort_x_fatigue'] = f.effort_jump.values * f.fatigue_views.values
    return f


MECH = {
    'monotony': ['mod_run', 'passive_run', 'mod_first'],
    'fatigue': ['fatigue_views', 'fatigue_time', 'prior_sittings_all', 'dwell_slope', 'dwell_slope_ok'],
    'stopping_points': ['new_section', 'sec_known', 'progress', 'progress_known', 'middleness'],
    'effort': ['effort_jump', 'effort_x_fatigue', 'item_lix', 'item_words'],
    'error': ['err_unresolved', 'err_resolved', 'err_ok_first', 'err_pending', 'recent_acc', 'wrong_in_sub',
              'exercise_after_unresolved'],
    'timing': ['prev_dwell_resid', 'prev_rapid', 'rapid_count'],
    'waiting': ['wait_total', 'wait_max', 'wait_share'],
}
MOMENTUM = [c for cols in MECH.values() for c in cols]
# expected sign of each feature on the hazard of ending at k (plan.md E4); None = no directional prediction
EXPECTED = {'mod_run': +1, 'passive_run': +1, 'mod_first': -1, 'fatigue_views': +1, 'fatigue_time': +1,
            'dwell_slope': -1, 'new_section': +1, 'progress': -1, 'middleness': +1, 'effort_jump': +1,
            'effort_x_fatigue': +1, 'item_lix': +1, 'err_unresolved': +1, 'err_resolved': None, 'recent_acc': -1,
            'wrong_in_sub': +1, 'exercise_after_unresolved': +1, 'prev_dwell_resid': -1, 'prev_rapid': +1,
            'rapid_count': +1, 'wait_total': +1, 'wait_share': +1}
