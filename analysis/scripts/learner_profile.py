"""Shared helpers for E16 / E17: learner-level profiles and the E10 choice design (copied from 46_mixed_logit.py).
Profiles summarise each learner's whole history: descriptive, not display-time features."""
import numpy as np, pandas as pd
from momentum import static_features, foldfit_features, sitting_table, EXERCISE

COV = ['organisation', 'education', 'guest', 'mobile_tablet', 'device_unknown', 'custom_lesson', 'log_sittings',
       'log_views_per_sitting', 'accuracy', 'accuracy_known', 'pace_log_dwell', 'evening_share']
PROFILE = COV + ['rushed_share', 'retry_rate', 'question_rate', 'video_share']


def learner_profiles(full):
    """One row per learner: context, behaviour and outcome shares (aggregates of the learner's own views)."""
    sit = full.groupby('sitting').agg(learner=('learner_id', 'first'), n=('k', 'size'), hour=('hour', 'first'),
                                      etype=('etype', 'first')).reset_index()
    obs = full.dwell_missing.values == 0
    q10 = np.quantile(full.log_dwell.values[obs], 0.10)
    g = full.assign(rushed=np.where(obs, (full.log_dwell.values < q10).astype(float), np.nan),
                    dwell_obs=np.where(obs, full.log_dwell.values, np.nan), retry=(full.n_retry > 0).astype(float),
                    question=(full.n_question > 0).astype(float),
                    custom=(full.lesson_type == 'custom').astype(float)).groupby('learner_id')
    L = pd.DataFrame({
        'n_views': g.size(), 'stop_rate': g.end.mean(),
        'organisation': g.account_class.first().eq('organisation_account').astype(float),
        'education': g.account_class.first().eq('education_account').astype(float),
        'guest': g.account_class.first().eq('guest_or_anonymous').astype(float),
        'mobile_tablet': g.device.first().isin(['Mobile', 'Tablet']).astype(float),
        'device_unknown': g.device.first().eq('unknown').astype(float),
        'custom_lesson': g.custom.mean(),
        'log_sittings': np.log(sit.groupby('learner').size()),
        'log_views_per_sitting': np.log(sit.groupby('learner').n.median()),
        'accuracy': g.n_correct.sum() / (g.n_correct.sum() + g.n_wrong.sum()).replace(0, np.nan),
        'pace_log_dwell': g.dwell_obs.median(),
        'evening_share': sit.assign(ev=((sit.hour >= 18) | (sit.hour < 6)).astype(float)).groupby('learner').ev.mean(),
        'rushed_share': g.rushed.mean(), 'retry_rate': g.retry.mean(), 'question_rate': g.question.mean(),
        'video_share': g.video_seen.mean()})
    L['accuracy_known'] = L.accuracy.notna().astype(float)
    for c in ('accuracy', 'pace_log_dwell', 'rushed_share'): L[c] = L[c].fillna(L[c].mean())
    ends = sit[sit.etype != 'censored'].groupby('learner').etype.value_counts(normalize=True).unstack(fill_value=0)
    for e in ('completed', 'paused', 'abandoned'): L['share_' + e] = ends[e].reindex(L.index) if e in ends else np.nan
    return L


def e10_design(full, clean):
    """Non-censored views, the 21 E5/E10 variables and the choice (0 continue, 1 stop, 2 complete)."""
    S = sitting_table(full); ST_full = static_features(full, clean)
    keep = (full.etype != 'censored').values
    FF = foldfit_features(full, S, np.arange(len(full)))[keep].reset_index(drop=True)
    d = full[keep].reset_index(drop=True); ST = ST_full[keep].reset_index(drop=True)
    choice = np.where(d.end.values == 0, 0, np.where(d.etype.values == 'completed', 2, 1)).astype(int)
    X = pd.DataFrame(index=d.index)
    X['k'] = d.k.clip(upper=30); X['first_view'] = (d.k == 1).astype(float); X['ci'] = d.ci.clip(upper=30)
    X['mod_text'] = (d.task_c == 'text').astype(float); X['mod_exercise'] = d.task_c.isin(EXERCISE).astype(float)
    X['mod_media'] = d.task_c.isin(['multimedia', 'diagram']).astype(float)
    X['guest'] = (d.account_class == 'guest_or_anonymous').astype(float); X['prior_lesson'] = (d.prior_sittings > 0).astype(float)
    known = ST.progress_known.values > 0
    X['fatigue_views'] = FF.fatigue_views.clip(upper=20).values; X['new_section'] = ST.new_section.values
    X['progress_known'] = ST.progress_known.values
    X['progress'] = np.where(known, ST.progress.values, 0); X['middleness'] = np.where(known, ST.middleness.values, 0)
    X['effort_jump'] = FF.effort_jump.values
    X['err_unresolved'] = ST.err_unresolved.values; X['err_resolved'] = ST.err_resolved.values
    X['acc_known'] = (ST.recent_acc.values >= 0).astype(float); X['recent_acc'] = ST.recent_acc.clip(lower=0).values
    X['rapid_count'] = FF.rapid_count.clip(upper=10).values; X['wait_share'] = ST.wait_share.values
    X['mod_run'] = ST.mod_run.clip(upper=10).values
    return d, X, choice
