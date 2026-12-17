import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data'); OUTD = os.path.join(ROOT, 'output')
# Location of the cleaned research layer (data/clean of the papers folder). Override with N3_DATA_DIR, as the private
# repo export does; no absolute path is hard-coded anywhere in the pipeline.
CLEAN = (os.environ.get('N3_DATA_DIR') or os.environ.get('DATA_DIR')   # plain DATA_DIR: private repo README / make_subdata.py
         or os.path.join(ROOT, '..', '..', '..', 'data', 'clean'))
SEED = 20271
FAMILIES = {
    'position': ['k', 'ci', 'subsec_in_sit', 'revisit', 'attempt_switch', 'k_att', 'prior_sittings', 'attempt_no'],
    # history of views 1..k-1 (known when view k is displayed)
    'interaction_hist': ['prev_log_dwell', 'prev_log_wall', 'prev_log_busy', 'prev_focus', 'prev_n_finish', 'prev_n_correct',
                         'prev_n_wrong', 'prev_n_pending', 'prev_first_wrong', 'prev_n_skip', 'prev_n_retry', 'prev_n_changed',
                         'prev_video_max_pct', 'prev_n_question', 'prev_n_media', 'prev_n_rp_turn',
                         'cum_wrong', 'cum_correct', 'cum_skip', 'cum_retry', 'cum_pending', 'cum_question', 'cum_acc',
                         'wrong_streak', 'elapsed_min', 'cum_mean_dwell', 'last3_dwell_rel'],
    'content': ['task_c', 'pmod_c', 'authored', 'log_item_len', 'n_options', 'media_item',
                'lesson_authored_share', 'lesson_n_subsections', 'language', 'lesson_type'],
    'context': ['account_class', 'device', 'country_g', 'lesson_class', 'hour', 'weekday'],
    # learner-visible text of the item as shown (from the production round, known at display time); tested in 35_text.py,
    # not part of the main models
    'content_text': ['log_text_words', 'text_sentences', 'text_lix', 'n_elements', 'log_instr_words'],
    # the current view's own interaction (known only when view k is exited)
    'interaction_now': ['log_dwell', 'log_wall', 'log_busy', 'dwell_missing', 'focus', 'n_finish', 'n_correct', 'n_wrong',
                        'n_pending', 'first_wrong', 'n_try', 'n_graded', 'n_retry', 'n_changed', 'n_skip', 'n_video_started',
                        'video_max_pct', 'video_seen', 'n_media', 'n_seek', 'n_question', 'n_pulse', 'n_summon', 'n_rp_turn'],
}
MODE = os.environ.get('MODE', 'display')   # display: prediction when view k is shown; exit: when view k is left
DISPLAY_FAMS = ['position', 'interaction_hist', 'content', 'context']
def fams_for(mode=None):
    mode = mode or MODE
    return DISPLAY_FAMS + (['interaction_now'] if mode == 'exit' else [])
CATS = ['task_c', 'pmod_c', 'language', 'lesson_type', 'account_class', 'device', 'country_g', 'lesson_class']
FAMILY_LABEL = {'position': 'Position', 'interaction_now': 'Interaction (current view)',
                'interaction_hist': 'Interaction (earlier views)', 'content': 'Content', 'context': 'Context'}

def load(tag=''):
    d = pd.read_csv(os.path.join(DATA, f'pp{tag}.csv.gz'), low_memory=False)
    d = d[d.label_ok].reset_index(drop=True)
    d['ts'] = pd.to_datetime(d.ts, utc=True, format='ISO8601')
    return d

def design(d, families=None, cols=None):
    """One-hot design matrix; returns X (DataFrame float) and column -> family map."""
    fams = families or fams_for()
    parts, fmap = [], {}
    for f in fams:
        for c in FAMILIES[f]:
            if cols is not None and c not in cols: continue
            if c in CATS:
                dm = pd.get_dummies(d[c].astype(str), prefix=c, dtype=float)
                parts.append(dm); fmap.update({x: f for x in dm.columns})
            else:
                parts.append(d[[c]].astype(float)); fmap[c] = f
    X = pd.concat(parts, axis=1)
    return X, fmap

def horizon_labels(d, h):
    n = d.groupby('sitting').k.transform('max')
    return ((n - d.k) < h).astype(int).values

def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan

def calib(y, p):
    import statsmodels.api as sm
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    m = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    slope = m.params[1]
    inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(inter), float(slope)

def ibs(d, p, H=10):
    out = []
    for h in range(1, H + 1):
        y = horizon_labels(d, h); q = 1 - (1 - p) ** h
        out.append(np.mean((q - y) ** 2))
    return float(np.mean(out))

def folds(d, n=5, seed=SEED):
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(gkf.split(d, d.end, groups=d.learner_id))

def temporal_split(d, q=0.7):
    st = d.groupby('sitting').ts.transform('min')
    cut = d.ts.quantile(q)
    tr = np.where(st < cut)[0]; te = np.where(st >= cut)[0]
    return tr, te, cut
