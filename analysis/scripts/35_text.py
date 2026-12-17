"""Item-text features (26 Oct 2026): does the learner-visible text of the item as shown add to the content family?
Compares the display-time gradient-boosted hazard (M3, same folds and seeds as 10_models.py) with
 (a) base: the paper's display-time feature set;
 (b) + text scalars (words, sentences, LIX readability, interactive elements, instruction words);
 (c) + text scalars + a TF-IDF (character n-grams) + truncated-SVD embedding of the item text, fitted on the training
     fold's item texts only;
 (d) as (c) with the embedding rows shuffled across views (control: same distribution, no link to the item).
Reports OOF AUC, learner-bootstrap paired differences against (a), permutation importance of the text family, and the
same on matched views only. Reads item texts from the production activities file through the round id; no text is
copied into the paper folder."""
import sys, os, json, ast, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from textfeat import item_text
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
NJ = int(os.environ.get('NJOBS', 5)); B = int(os.environ.get('NBOOT', 1000)); K = 16
d = load(); y = d.end.values; fl = folds(d); early = d.k.values <= 3
Xb, fmap = design(d)                                        # base: display-time families
Xt, fmap_t = design(d, families=fams_for() + ['content_text'])
TXT = [c for c in Xt.columns if fmap_t[c] == 'content_text']
# item texts by round (only rounds that occur in the table)
need = set(d['round'].dropna().astype(str))
texts = {}
with open(os.path.join(CLEAN, 'prod', 'activities.jsonl')) as f:
    for line in f:
        dd = json.loads(line)
        if dd['round'] in need and dd['round'] not in texts:
            ch = dd.get('chunk')
            if isinstance(ch, str):
                try: ch = ast.literal_eval(ch)
                except Exception: pass
            texts[dd['round']] = item_text(ch)
rid = d['round'].astype(str).where(d['round'].notna(), '')
doc = rid.map(lambda r: texts.get(r, '')).fillna('').values
has_text = np.array([len(t) > 0 for t in doc])
res = {'n_rounds_with_text': int(sum(1 for v in texts.values() if v)), 'views_with_text': int(has_text.sum()),
       'views_with_text_share': float(has_text.mean()), 'svd_components': K}

def gb(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=seed, early_stopping=False)

def embed(tr, te, shuffle=False, seed=0):
    """SVD embedding of TF-IDF character n-grams, fitted on the training fold's unique texts; -1 rows for views without text."""
    tr_docs = pd.unique(doc[tr][has_text[tr]])
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_features=30000, sublinear_tf=True).fit(tr_docs)
    svd = TruncatedSVD(n_components=K, random_state=SEED).fit(vec.transform(tr_docs))
    E = np.full((len(d), K), -1.0)
    idx = np.where(has_text)[0]
    E[idx] = svd.transform(vec.transform(doc[idx]))
    if shuffle:
        rng = np.random.default_rng(SEED + seed); E[idx] = E[idx][rng.permutation(len(idx))]
    return pd.DataFrame(E, columns=[f'svd{j}' for j in range(K)], index=d.index)

def run_fold(i, tr, te, cfg, sub=None):
    X = Xb if cfg == 'base' else Xt
    if cfg in ('svd', 'svd_shuffled'):
        X = pd.concat([X, embed(tr, te, shuffle=(cfg == 'svd_shuffled'), seed=i)], axis=1)
    if sub is not None: tr = tr[sub[tr]]; te = te[sub[te]]
    ps = []
    for s in (1, 2, 3):
        m = gb(s).fit(X.iloc[tr], y[tr]); ps.append(m.predict_proba(X.iloc[te])[:, 1])
    p = np.mean(ps, axis=0)
    out = {'te': te, 'p': p}
    if cfg == 'text':   # permutation importance of the text and content families in the text model (seed 1 fit)
        m = gb(1).fit(X.iloc[tr], y[tr]); Xe = X.iloc[te].copy(); base = m.predict_proba(Xe)[:, 1]
        rng = np.random.default_rng(SEED + i); perm = []
        for fam, cols in (('content_text', TXT), ('content', [c for c in X.columns if fmap_t[c] == 'content']),
                          ('content_all', [c for c in X.columns if fmap_t[c] in ('content', 'content_text')])):
            for rep in range(5):
                Xp = Xe.copy(); pr = rng.permutation(len(Xe)); Xp[cols] = Xe[cols].values[pr]
                pp = m.predict_proba(Xp)[:, 1]
                for name, msk in (('all', np.ones(len(te), bool)), ('early', early[te]), ('late', ~early[te])):
                    perm.append({'fold': i, 'family': fam, 'rep': rep, 'subset': name,
                                 'drop': auc(y[te][msk], base[msk]) - auc(y[te][msk], pp[msk])})
        out['perm'] = perm
    return out

def oof(cfg, sub=None):
    t = time.time()
    R = Parallel(n_jobs=NJ)(delayed(run_fold)(i, tr, te, cfg, sub) for i, (tr, te) in enumerate(fl))
    p = np.full(len(d), np.nan)
    for r in R: p[r['te']] = r['p']
    print(cfg, 'matched-only' if sub is not None else '', round(time.time() - t), 's', round(auc(y[~np.isnan(p)], p[~np.isnan(p)]), 4), flush=True)
    return p, [x for r in R for x in r.get('perm', [])]

P = {}; perm = []
for cfg in ('base', 'text', 'svd', 'svd_shuffled'):
    P[cfg], pm = oof(cfg); perm += pm
mt = d.matched.values == 1
for cfg in ('base', 'text'):
    P['matched_' + cfg], _ = oof(cfg, sub=mt)
cv = pd.read_csv(os.path.join(DATA, 'pred_cv_end_display.csv.gz'))
res['base_vs_cached_M3_max_abs_diff'] = float(np.nanmax(np.abs(P['base'] - cv.M3.values)))

def metrics(p, msk):
    return {'auc': float(auc(y[msk], p[msk])), 'auc_early': float(auc(y[msk & early], p[msk & early])),
            'auc_late': float(auc(y[msk & ~early], p[msk & ~early]))}
res['auc'] = {k: metrics(v, ~np.isnan(v)) for k, v in P.items()}
# learner-bootstrap paired differences against base (same rows)
rng = np.random.default_rng(SEED); L = d.learner_id.unique(); idx = d.groupby('learner_id').indices
def boot(pa, pb, msk):
    out = []
    for b in range(B):
        s = rng.choice(L, len(L), replace=True); rows = np.concatenate([idx[l] for l in s]); rows = rows[msk[rows]]
        out.append(roc_auc_score(y[rows], pa[rows]) - roc_auc_score(y[rows], pb[rows]))
    out = np.array(out)
    return {'d': float(out.mean()), 'lo': float(np.percentile(out, 2.5)), 'hi': float(np.percentile(out, 97.5))}
from sklearn.metrics import roc_auc_score
ok = np.ones(len(d), bool)
res['diff'] = {'text_vs_base': boot(P['text'], P['base'], ok), 'svd_vs_base': boot(P['svd'], P['base'], ok),
               'svd_vs_text': boot(P['svd'], P['text'], ok), 'shuffled_vs_base': boot(P['svd_shuffled'], P['base'], ok),
               'svd_vs_shuffled': boot(P['svd'], P['svd_shuffled'], ok),
               'matched_text_vs_base': boot(P['matched_text'], P['matched_base'], mt)}
pm = pd.DataFrame(perm)
pi = pm.groupby(['subset', 'family']).drop.agg(['mean', 'std']).reset_index()
fm = pm.groupby(['subset', 'family', 'fold']).drop.mean().reset_index()
pi = pi.merge(fm.groupby(['subset', 'family']).drop.agg(lo='min', hi='max').reset_index(), on=['subset', 'family'])
res['perm'] = pi.to_dict('records')
# descriptive: observed hazard by text-length tercile among matched views with text, and by LIX tercile
mv = d[(d.log_text_words > 0)]
for col, name in (('log_text_words', 'words'), ('text_lix', 'lix')):
    q = mv[col].quantile([1 / 3, 2 / 3]).values
    res[f'hazard_by_{name}'] = {'low': float(mv[mv[col] <= q[0]].end.mean()), 'mid': float(mv[(mv[col] > q[0]) & (mv[col] <= q[1])].end.mean()),
                                'high': float(mv[mv[col] > q[1]].end.mean()), 'cut_low': float(q[0]), 'cut_high': float(q[1])}
json.dump(res, open(os.path.join(OUTD, 'text_rq2.json'), 'w'), indent=1, default=str)
pd.DataFrame({k: v for k, v in P.items()}).assign(row=np.arange(len(d))).to_csv(os.path.join(DATA, 'pred_cv_text_display.csv.gz'), index=False)
print(json.dumps({k: v for k, v in res.items() if k != 'perm'}, indent=1)); print(pi.round(4).to_string())
