"""E14 (plan.md): answer-history features, knowable when view k is displayed.

Per view j, the learner's submissions are counted when stamped between display_j and exit_j + TOL (the WP1 rule,
analysis/semantic_analysis/embeddings.py). Only counts and timestamps are kept: no learner text leaves this module.
For view k, a submission on an earlier view j < k of the same sitting is used only if stamped before display_k."""
import os, json
import numpy as np, pandas as pd

TOL = np.timedelta64(2000, 'ms')
AH = ['ah_prev_submitted', 'ah_prev_typed', 'ah_prev_log_chars', 'ah_prev_rel_log_chars', 'ah_prev_log_t_submit',
      'ah_n_typed', 'ah_frac_submitted', 'ah_since_submit']


def _chars(me):
    """Number of characters the learner typed in one submission (the text itself is not kept)."""
    n = 0
    if isinstance(me.get('answer'), str): n += len(me['answer'].strip())
    if isinstance(me.get('answers'), dict): n += sum(len(v.strip()) for v in me['answers'].values() if isinstance(v, str))
    if isinstance(me.get('questions'), list): n += sum(len(v.strip()) for v in me['questions'] if isinstance(v, str))
    return n


def _t(x):
    t = pd.to_datetime(x, utc=True, errors='coerce', format='mixed')
    return np.datetime64('NaT', 'ns') if pd.isna(t) else t.tz_convert(None).to_datetime64().astype('datetime64[ns]')


def view_submissions(d, clean):
    """Per view of d: first submission time (NaT if none) and characters typed, from prod/activities.jsonl."""
    need = set(d['round'].dropna().astype(str)); eng = {}
    with open(os.path.join(clean, 'prod', 'activities.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['round'] in need and r['round'] not in eng:
                eng[r['round']] = [(_t(g['submitted_at']), _chars(g.get('modality_engagement') or {}))
                                   for g in (r.get('engagement') or []) if isinstance(g, dict) and g.get('submitted_at')]
    shown = np.array([_t(x) for x in d['display_ts'].values], dtype='datetime64[ns]')
    exit_ts = np.array([_t(x) for x in d['ts'].values], dtype='datetime64[ns]')
    return submissions_table(d['round'].astype(str).where(d['round'].notna(), '').values, shown, exit_ts, eng, d.index)


def submissions_table(rid, shown, exit_ts, eng, index):
    """Core of view_submissions, separated for tests: eng maps round -> [(submit time, chars)]."""
    first = np.full(len(rid), np.datetime64('NaT', 'ns')); chars = np.zeros(len(rid))
    for i, r in enumerate(rid):
        for t, n in eng.get(r, []):
            if np.isnat(t) or t > exit_ts[i] + TOL: continue
            if not np.isnat(shown[i]) and t < shown[i]: continue
            if np.isnat(first[i]) or t < first[i]: first[i] = t
            chars[i] += n
    return pd.DataFrame({'first_submit': first, 'chars': chars, 'display': shown}, index=index)


def history_features(d, V):
    """AH columns for every view of d (needs sitting, k), from V = view_submissions(d). Earlier views only."""
    out = np.zeros((len(d), len(AH)))
    order = d[['sitting', 'k']].assign(_i=np.arange(len(d))).sort_values(['sitting', 'k'])
    sub_all, ch_all, disp_all = V['first_submit'].values, V['chars'].values, V['display'].values
    for _, g in order.groupby('sitting', sort=False):
        idx = g['_i'].values; sub_t, ch, disp = sub_all[idx], ch_all[idx], disp_all[idx]
        for p in range(len(idx)):
            known = np.array([not np.isnat(sub_t[j]) and (np.isnat(disp[p]) or sub_t[j] < disp[p]) for j in range(p)], bool)
            typed = known & (ch[:p] > 0)
            row = np.zeros(len(AH))
            if p > 0:
                j = p - 1; lc = np.log1p(ch[j]) if typed[j] else 0.0
                earlier = np.log1p(ch[:j][typed[:j]])
                row[0] = float(known[j]); row[1] = float(typed[j]); row[2] = lc
                row[3] = lc - earlier.mean() if typed[j] and len(earlier) else 0.0
                if known[j] and not np.isnat(disp[j]):
                    row[4] = np.log1p(max((sub_t[j] - disp[j]) / np.timedelta64(1, 's'), 0.0))
                row[6] = known.mean()
            row[5] = typed.sum()
            last = np.where(known)[0]
            row[7] = (p - last[-1]) if len(last) else p + 1
            out[idx[p]] = row
    return pd.DataFrame(out, index=d.index, columns=AH)
