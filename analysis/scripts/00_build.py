"""Build the person-period (one row per chunk view) table with labels and features.
Reads only data/clean/ (posthog events, posthog learners/person_lesson, prod). Writes analysis/data/pp.csv.gz,
analysis/data/sittings.csv.gz and analysis/output/build.json."""
import json, ast, sys, os, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, CLEAN
from textfeat import item_text, text_feats
GAP_MIN = float(os.environ.get('GAP_MIN', 30))
FOLLOW_D = float(os.environ.get('FOLLOW_D', 14))
TAG = os.environ.get('TAG', '')
OUT = os.path.join(ROOT, 'data'); os.makedirs(OUT, exist_ok=True)
log = {}

ev = lambda f: pd.read_csv(os.path.join(CLEAN, 'posthog', 'events', f + '.csv'), low_memory=False)
ce = ev('chunk_exited'); log['raw_chunk_exits'] = len(ce)
ce = ce[ce.attempt.notna()].copy(); log['with_session'] = len(ce)
log['with_session_sessions'] = ce.attempt.nunique(); log['with_session_learners'] = ce.learner_id.nunique()
ce['ts'] = pd.to_datetime(ce.ts, utc=True, format='ISO8601')
DATA_END = ce.ts.max()
L = pd.read_csv(os.path.join(CLEAN, 'posthog', 'learners.csv'))
# modal learner per attempt (identity merges)
modal = ce.groupby('attempt').learner_id.agg(lambda s: s.value_counts().index[0])
log['attempts_multi_learner'] = int((ce.groupby('attempt').learner_id.nunique() > 1).sum())
ce['learner_id'] = ce.attempt.map(modal)
ce = ce.merge(L[['learner_id', 'account_class', 'device', 'country']], on='learner_id', how='left')
excl = {}
m = ce.learner_known.astype(str) != 'True'; excl['learner_unknown'] = int(m.sum()); ce = ce[~m]
m = ce.account_class == 'research_participant'; excl['research_participant'] = int(m.sum()); ce = ce[~m]
m = ce.lesson_class == 'research_study'; excl['research_study_lesson'] = int(m.sum()); ce = ce[~m]
m = ce.lesson_class.isin(['unknown']) | ce.lesson.isna(); excl['no_lesson_label'] = int(m.sum()); ce = ce[~m]
m = ce.account_class.isna(); excl['no_account_class'] = int(m.sum()); ce = ce[~m]
# Shared attempt id (CLEANING.md section 9): keep only sessions whose attempt exists in the production export; the rest
# belong to attempts the production cleaning deleted (previews, demo tenants, internal/test accounts).
PA = pd.read_csv(os.path.join(CLEAN, 'prod', 'lesson_attempts.csv'))
log['sessions_joining_prod'] = float(ce.drop_duplicates('attempt').attempt.isin(PA.attempt).mean())
m = ~ce.attempt.isin(PA.attempt); excl['attempt_not_in_prod'] = int(m.sum()); excl['attempt_not_in_prod_sessions'] = int(ce[m].attempt.nunique()); ce = ce[~m]
ce = ce.merge(PA[['attempt', 'curriculum']], on='attempt', how='left')
log['exclusions_rows'] = excl
ce = ce.sort_values(['learner_id', 'lesson', 'ts']).reset_index(drop=True)
ce['ll'] = ce.learner_id + '|' + ce.lesson.astype(str)

# ---- link other events to the view during which they happened (next chunk exit of the same session) ----
def link(df, name):
    df = df[df.attempt.notna() & df.attempt.isin(ce.attempt.unique())].copy()
    df['ts'] = pd.to_datetime(df.ts, utc=True, format='ISO8601')
    df = df.sort_values('ts')
    tgt = ce[['attempt', 'ts']].copy(); tgt['row'] = tgt.index; tgt = tgt.sort_values('ts')
    out = pd.merge_asof(df, tgt.rename(columns={'ts': 'ets'}), left_on='ts', right_on='ets', by='attempt',
                        direction='forward', tolerance=pd.Timedelta('2s') + pd.Timedelta(hours=24 * 60))
    log[f'link_{name}_events'] = len(df); log[f'link_{name}_linked'] = int(out.row.notna().sum())
    return out[out.row.notna()].astype({'row': int})

fin = link(ev('finish'), 'finish')
fin['pend'] = fin.pending.astype(str) == 'True'
fin['iscorr'] = fin.is_correct.astype(str) == 'True'
fin['wrong'] = (fin.is_correct.astype(str) == 'False') & ~fin.pend
g = fin.groupby('row')
F = pd.DataFrame({'n_finish': g.size(), 'n_correct': g.iscorr.sum(), 'n_wrong': g.wrong.sum(), 'n_pending': g.pend.sum(),
                  'video_pct_finish': g.completion_pct.max()})
F['first_wrong'] = g.apply(lambda d: bool(d.sort_values('ts').wrong.iloc[0]))
att = link(ev('attempts'), 'attempts')
A = pd.crosstab(att.row, att.event).rename(columns={'attempt': 'n_try', 'activity_graded': 'n_graded', 'activity_retried': 'n_retry',
                                                     'answer_changed': 'n_changed', 'skip': 'n_skip'})
vid = link(ev('video'), 'video')
V = pd.DataFrame({'n_video_started': vid[vid.event == 'video_started'].groupby('row').size(),
                  'video_max_pct': vid[vid.event == 'video_progress'].groupby('row').completion_pct.max(),
                  'n_media': vid[vid.event.isin(['media_viewed', 'podcast_played'])].groupby('row').size(),
                  'n_seek': vid[vid.event.isin(['video_seek', 'video_rewound'])].groupby('row').size()})
tut = link(ev('tutor'), 'tutor')
T = pd.crosstab(tut.row, tut.event).rename(columns={'question_asked': 'n_question', 'pulse_check_answered': 'n_pulse',
                                                     'character_summoned': 'n_summon'})
rp = link(ev('roleplay'), 'roleplay')
R = pd.DataFrame({'n_rp_turn': rp[rp.event == 'roleplay_turn'].groupby('row').size()})
for D in (F, A, V, T, R):
    ce = ce.join(D, how='left')
for c in ['n_finish', 'n_correct', 'n_wrong', 'n_pending', 'n_try', 'n_graded', 'n_retry', 'n_changed', 'n_skip',
          'n_video_started', 'n_media', 'n_seek', 'n_question', 'n_pulse', 'n_summon', 'n_rp_turn']:
    if c not in ce: ce[c] = 0
    ce[c] = ce[c].fillna(0).astype(float)
ce['first_wrong'] = ce.first_wrong.fillna(False).astype(float)
ce['video_max_pct'] = ce[['video_max_pct', 'video_pct_finish']].max(axis=1)
ce['video_seen'] = ce.video_max_pct.notna().astype(float)
ce['video_max_pct'] = ce.video_max_pct.fillna(-1)

# ---- sittings ----
# A sitting is a run of views of one learner on one lesson (any lesson attempt) without a gap over GAP_MIN minutes;
# an immediate restart of the lesson in a new attempt therefore does not end the sitting.
gap = ce.groupby('ll').ts.diff().dt.total_seconds() / 60
ce['new_sit'] = gap.isna() | (gap > GAP_MIN)
ce['sit_no'] = ce.groupby('ll').new_sit.cumsum()
ce['sitting'] = ce.ll + '_' + ce.sit_no.astype(int).astype(str)
nxt = ce.groupby('ll').ts.shift(-1)
ce['end'] = (nxt.isna() | ((nxt - ce.ts).dt.total_seconds() / 60 > GAP_MIN)).astype(int)
ce['censored_end'] = (ce.end == 1) & ((DATA_END - ce.ts).dt.total_seconds() / 60 < GAP_MIN)
ce['k'] = ce.groupby('sitting').cumcount() + 1
ce['k_att'] = ce.groupby('attempt').cumcount() + 1

# ---- end types ----
S = ce.groupby('sitting').agg(attempt=('attempt', 'first'), learner_id=('learner_id', 'first'), lesson=('lesson', 'first'),
                              start=('ts', 'min'), stop=('ts', 'max'), n_views=('k', 'max')).reset_index()
lc = ev('lesson'); lc = lc[lc.event == 'lesson_completed'].copy(); lc['ts'] = pd.to_datetime(lc.ts, utc=True, format='ISO8601')
comp = lc.groupby(['learner_id', 'lesson']).ts.apply(list).to_dict()
# all views by learner x lesson (any attempt, incl. views in sittings excluded? use the analysed table)
allv = ce.groupby(['learner_id', 'lesson']).ts.apply(lambda s: np.sort(s.values)).to_dict()
def etype(r):
    cs = comp.get((r.learner_id, r.lesson), [])
    if any((t >= r.start - pd.Timedelta(minutes=1)) and (t <= r.stop + pd.Timedelta(minutes=GAP_MIN)) for t in cs):
        return 'completed'
    later = allv[(r.learner_id, r.lesson)]
    nxt_t = later[later > r.stop.to_datetime64()]
    if len(nxt_t):
        return 'paused'
    if (DATA_END - r.stop).total_seconds() / 86400 >= FOLLOW_D:
        return 'abandoned'
    return 'censored'
S['etype'] = S.apply(etype, axis=1)
def ret_delay(r):
    later = allv[(r.learner_id, r.lesson)]; n = later[later > r.stop.to_datetime64()]
    return (pd.Timestamp(n[0], tz='UTC') - r.stop).total_seconds() / 3600 if len(n) else np.nan
S['return_h'] = S.apply(ret_delay, axis=1)
S['completed_later'] = S.apply(lambda r: any(t > r.stop + pd.Timedelta(minutes=GAP_MIN) for t in comp.get((r.learner_id, r.lesson), [])), axis=1)
ce = ce.merge(S[['sitting', 'etype']], on='sitting', how='left')
ce['sit_index'] = ce.groupby(['learner_id', 'lesson']).sitting.transform(lambda s: pd.factorize(s)[0])  # prior sittings
# sittings in time order per learner x lesson: factorize follows row order (sorted by attempt, ts) -> recompute by start
order = S.sort_values('start').groupby(['learner_id', 'lesson']).cumcount()
ce['prior_sittings'] = ce.sitting.map(dict(zip(S.sitting, order))).astype(float)

# ---- interaction features ----
# Two prediction moments. At DISPLAY of view k only the views 1..k-1 are known (lagged features below);
# at EXIT of view k the current view's own interaction is also known (the `interaction_now` family).
grp = ce.groupby('sitting')
ce['log_dwell'] = np.log1p(ce.engaged_ms.fillna(0) / 1000)
ce['log_wall'] = np.log1p(ce.wall_ms.fillna(0) / 1000)
ce['log_busy'] = np.log1p(ce.busy_ms.fillna(0) / 1000)
ce['dwell_missing'] = ce.engaged_ms.isna().astype(float)
ce['focus'] = (ce.engaged_ms / ce.wall_ms.replace(0, np.nan)).clip(0, 1).fillna(1)
LAG = ['log_dwell', 'log_wall', 'log_busy', 'focus', 'n_finish', 'n_correct', 'n_wrong', 'n_pending', 'first_wrong',
       'n_skip', 'n_retry', 'n_changed', 'video_max_pct', 'n_question', 'n_media', 'n_rp_turn']
for c in LAG:
    ce['prev_' + c] = grp[c].shift(1).fillna(-1 if c in ('log_dwell', 'log_wall', 'log_busy', 'focus', 'video_max_pct') else 0)
for c in ['n_wrong', 'n_correct', 'n_skip', 'n_retry', 'n_pending', 'n_question']:
    ce['cum_' + c[2:]] = grp[c].cumsum() - ce[c]          # through view k-1
ce['cum_acc'] = (ce.cum_correct / (ce.cum_correct + ce.cum_wrong)).fillna(-1)
ws = np.zeros(len(ce)); prev_s = None; cur = 0
for i, (s, w, c) in enumerate(zip(ce.sitting.values, ce.n_wrong.values, ce.n_correct.values)):
    if s != prev_s: cur = 0; prev_s = s
    ws[i] = cur                                            # streak through view k-1
    if w > 0 and c == 0: cur += 1
    elif c > 0: cur = 0
ce['wrong_streak'] = ws
prev_exit = grp.ts.shift(1)
ce['display_ts'] = prev_exit.fillna(ce.ts - pd.to_timedelta(ce.wall_ms.fillna(0), unit='ms'))
st = ce.groupby('sitting').display_ts.transform('min')
ce['elapsed_min'] = (ce.display_ts - st).dt.total_seconds() / 60
ce['cum_mean_dwell'] = grp.log_dwell.transform(lambda s: s.expanding().mean().shift(1)).fillna(-1)
ce['last3_dwell_rel'] = (grp.log_dwell.transform(lambda s: s.rolling(3, min_periods=1).mean().shift(1)) - ce.cum_mean_dwell).fillna(0)
ce['revisit'] = (grp.ci.diff() == 0).astype(float)
ce['attempt_switch'] = (grp.attempt.shift(1).notna() & (grp.attempt.shift(1) != ce.attempt)).astype(float)
ce['ci_drop'] = (grp.ci.diff() < 0).astype(float)
ce['subsec_in_sit'] = grp.ci_drop.cumsum() + 1
ce['ci'] = ce.ci.astype(float)
ce['attempt_no'] = ce.attempt_no.fillna(1).astype(float)
ce['hour'] = ce.display_ts.dt.hour.astype(float)
ce['weekday'] = ce.display_ts.dt.weekday.astype(float)
TASKMAP = {'text': 'text', 'interactive': 'interactive', 'multimedia': 'multimedia', 'open_input': 'open',
           'fill_blank': 'fill', 'quiz': 'quiz', 'diagram': 'diagram', 'role-play-task': 'roleplay'}
ce['task_c'] = ce.task.map(TASKMAP).fillna('other')

# ---- production match (content features) ----
r = pd.read_csv(os.path.join(CLEAN, 'prod', 'rounds.csv'), usecols=['round', 'generation', 'order', 'premade'])
gen = pd.read_csv(os.path.join(CLEAN, 'prod', 'generations.csv'))
rows = []
def strlen(x):
    if isinstance(x, str): return len(x)
    if isinstance(x, dict): return sum(strlen(v) for k, v in x.items() if k not in ('character', 'format', 'subtype', 'url', 'src', 'id'))
    if isinstance(x, list): return sum(strlen(v) for v in x)
    return 0
with open(os.path.join(CLEAN, 'prod', 'activities.jsonl')) as f:
    for line in f:
        d = json.loads(line)
        try: ch = ast.literal_eval(d['chunk']) if isinstance(d.get('chunk'), str) else d.get('chunk')
        except Exception: ch = d.get('chunk')
        ilen = strlen(ch)
        nopt = len(ch.get('options', []) or []) if isinstance(ch, dict) and isinstance(ch.get('options'), list) else 0
        try: e = ast.literal_eval(d['engagement']) if isinstance(d.get('engagement'), str) else d.get('engagement')
        except Exception: e = None
        for p in (e or []):
            if p.get('submitted_at'):
                rows.append((d['round'], d.get('modality'), ilen, nopt, p['submitted_at'], bool(p.get('skipped')), (p.get('modality_engagement') or {}).get('dwell_ms')))
act = pd.DataFrame(rows, columns=['round', 'pmod', 'item_len', 'n_options', 'sub', 'p_skipped', 'dwell'])
act['pts'] = pd.to_datetime(act['sub'], utc=True, format='ISO8601')
act = act.merge(r, on='round').merge(gen[['generation', 'lesson', 'subsection', 'curriculum']], on='generation')
log['prod_activity_plays'] = len(act)
# lesson-level authored share and subsection count from production (all generations, not only matched)
les_auth = r.merge(gen[['generation', 'lesson']], on='generation').groupby('lesson').premade.mean()
les_subs = gen.groupby('lesson').subsection.nunique()
# Content features of each view come from the production round shown for it (exact join below). A submission-time
# match (lesson + 5 s) is kept only as a validation of dwell agreement.
rr = r.merge(gen[['generation', 'lesson']], on='generation')
rcr = pd.read_csv(os.path.join(CLEAN, 'prod', 'rounds.csv'), usecols=['round', 'created_at'])
rr = rr.merge(rcr, on='round'); rr['cts'] = pd.to_datetime(rr.created_at, utc=True, format='ISO8601')
first_act = act.drop_duplicates('round')[['round', 'pmod', 'item_len', 'n_options']]
allact = []
with open(os.path.join(CLEAN, 'prod', 'activities.jsonl')) as f:
    for line in f:
        dd = json.loads(line)
        try: ch = ast.literal_eval(dd['chunk']) if isinstance(dd.get('chunk'), str) else dd.get('chunk')
        except Exception: ch = dd.get('chunk')
        nopt = len(ch.get('options', []) or []) if isinstance(ch, dict) and isinstance(ch.get('options'), list) else 0
        allact.append((dd['round'], dd.get('modality'), strlen(ch), nopt) + text_feats(item_text(ch), ch))
TXT = ['text_words', 'text_sentences', 'text_lix', 'n_elements', 'instr_words']
allact = pd.DataFrame(allact, columns=['round', 'pmod', 'item_len', 'n_options'] + TXT).drop_duplicates('round')
rr = rr.merge(allact, on='round', how='left')
# Exact join (CLEANING.md section 9): attempt -> curriculum -> generations -> rounds -> activities. The view at
# position ci of a subsection is the round with order == ci in the same curriculum; among rounds of that position
# (one per subsection and per regeneration) we take the one delivered most recently before the view was left.
rr2 = rr.merge(gen[['generation', 'curriculum']], on='generation').rename(columns={'order': 'ci_r'})
rr2['ci_r'] = rr2.ci_r.astype(float)
RR = rr2.sort_values('cts')[['cts', 'curriculum', 'ci_r', 'round', 'pmod', 'item_len', 'n_options', 'premade'] + TXT]
A = ce[['ts', 'curriculum', 'ci']].rename(columns={'ci': 'ci_r'}).astype({'ci_r': float}).reset_index().sort_values('ts')
mm = pd.merge_asof(A, RR, left_on='ts', right_on='cts', by=['curriculum', 'ci_r'], direction='backward')
mm = mm.dropna(subset=['round']).set_index('index')
log['match_lag_median_s'] = float((mm.ts - mm.cts).dt.total_seconds().median())
ce = ce.join(mm[['round', 'pmod', 'item_len', 'n_options', 'premade'] + TXT]).sort_values(['learner_id', 'lesson', 'ts']).reset_index(drop=True)
# validation: submission-time match and dwell agreement
vs = pd.merge_asof(ce[['ts', 'lesson', 'engaged_ms']].reset_index().sort_values('ts'), act.sort_values('pts')[['pts', 'lesson', 'dwell' if 'dwell' in act else 'round']],
                   left_on='ts', right_on='pts', by='lesson', direction='nearest', tolerance=pd.Timedelta('5s'))
log['submit_match_rate'] = float(vs.pts.notna().mean())
ce['matched'] = ce.pmod.notna().astype(float)
prod_window = ce.ts >= act.pts.min()
log['prod_first_play'] = str(act.pts.min())
log['match_rate_views_in_window'] = float(ce.loc[prod_window, 'matched'].mean())
log['match_rate_views_all'] = float(ce.matched.mean())
log['match_rate_sittings_any'] = float(ce[prod_window].groupby('sitting').matched.max().mean())
ok = vs.pts.notna() & vs.engaged_ms.notna() & vs.dwell.notna()
log['dwell_agreement_spearman'] = float(vs[ok][['engaged_ms', 'dwell']].corr(method='spearman').iloc[0, 1])
log['match_rate_by_end'] = ce.groupby('end').matched.mean().to_dict()
PMOD = {'text-statement': 'text', 'text-band': 'text', 'explanation': 'text', 'concept': 'text',
        'open-answer': 'open', 'open-answer-question': 'open', 'qa': 'open',
        'video': 'video', 'image': 'image', 'generated-image': 'image',
        'mcq': 'mcq', 'multiple-choice-question': 'mcq', 'fill-blank': 'fill', 'fill-in-the-blank-question': 'fill',
        'categorization': 'drag', 'connection': 'drag', 'sequencing': 'drag',
        'decision-tree': 'diagram', 'flowchart': 'diagram', 'mindmap': 'diagram', 'quadrant-diagram': 'diagram', 'diagram-flowchart': 'diagram',
        'mini-role-play': 'roleplay', 'browser-task': 'browser'}
ce['pmod_c'] = ce.pmod.map(PMOD).where(ce.pmod.notna(), 'unmatched').fillna('other')
ce['authored'] = ce.premade.map({True: 1.0, False: 0.0}).fillna(-1)
ce['log_item_len'] = np.log1p(ce.item_len).fillna(-1)
ce['n_options'] = ce.n_options.fillna(-1)
ce['media_item'] = ce.pmod_c.isin(['video', 'image']).astype(float)
# content_text family (learner-visible text of the matched item; -1 when unmatched)
ce['log_text_words'] = np.log1p(ce.text_words).fillna(-1)
ce['text_sentences'] = ce.text_sentences.fillna(-1)
ce['text_lix'] = ce.text_lix.fillna(-1)
ce['n_elements'] = ce.n_elements.fillna(-1)
ce['log_instr_words'] = np.log1p(ce.instr_words).fillna(-1)
log['text_match_rate_views_in_window'] = float(ce.loc[prod_window, 'text_words'].notna().mean())
log['text_nonempty_rate_matched'] = float((ce.loc[ce.matched == 1, 'text_words'] > 0).mean())
ce['lesson_authored_share'] = ce.lesson.map(les_auth).fillna(-1)
ce['lesson_n_subsections'] = ce.lesson.map(les_subs).fillna(-1)
tp = pd.read_csv(os.path.join(CLEAN, 'prod', 'templates.csv'))
tpm = tp.groupby('lesson').agg(language=('language', lambda s: s.mode().iloc[0] if len(s.mode()) else 'unk'),
                               lesson_type=('lesson_type', lambda s: s.mode().iloc[0] if len(s.mode()) else 'unk'))
ce['language'] = ce.lesson.map(tpm.language).fillna('unknown')
ce.loc[~ce.language.isin(['en', 'fr', 'de']), 'language'] = 'other'
ce['lesson_type'] = ce.lesson.map(tpm.lesson_type).fillna('unknown')
# ---- context ----
pl = pd.read_csv(os.path.join(CLEAN, 'posthog', 'person_lesson.csv'))
src = pl.groupby(['learner_id', 'lesson']).source.first()
ce['source'] = [src.get((a, b), np.nan) for a, b in zip(ce.learner_id, ce.lesson)]
ce['source'] = ce.source.fillna('unknown')  # NOT used as a feature: person_lesson.source is filled by completion events (future)
ce['device'] = ce.device.fillna('unknown')
ce['country_g'] = ce.country.where(ce.country.isin(['US', 'CA', 'GB', 'CH', 'ZA', 'IN', 'MX']), 'other').fillna('other')

ce['label_ok'] = ~ce.censored_end
log['n_views'] = len(ce); log['n_sittings'] = ce.sitting.nunique(); log['n_attempts'] = ce.attempt.nunique()
log['n_learners'] = ce.learner_id.nunique(); log['n_lessons'] = ce.lesson.nunique()
log['first_ts'] = str(ce.ts.min()); log['last_ts'] = str(DATA_END)
log['censored_end_rows'] = int(ce.censored_end.sum())
log['etype_counts'] = S[S.sitting.isin(ce.sitting)].etype.value_counts().to_dict()
keep_cols = [c for c in ce.columns if c not in ('event', 'template', 'new_sit', 'busy_ms', 'video_pct_finish', 'pmod', 'premade', 'item_len', 'country', 'task', 'learner_known', 'll', 'text_words', 'instr_words')]
ce[keep_cols].to_csv(os.path.join(OUT, f'pp{TAG}.csv.gz'), index=False)
S.to_csv(os.path.join(OUT, f'sittings{TAG}.csv.gz'), index=False)
json.dump(log, open(os.path.join(ROOT, 'output', f'build{TAG}.json'), 'w'), indent=1, default=str)
print(json.dumps(log, indent=1, default=str))
