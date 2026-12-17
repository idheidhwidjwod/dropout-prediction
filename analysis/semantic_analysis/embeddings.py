"""Item-text embeddings for package 1 (item meaning), shared by the analysis scripts (28 Nov 2026).

Every unique learner-visible item text (textfeat.item_text, no answer keys) is encoded once and the matrix is cached in
DATA (git-ignored); later runs and teammates read the cache. Row i of the matrix belongs to uniq[i]; the empty text
(views without a matched round) gets a row of zeros.

Backends
  azure  Azure OpenAI text-embedding-3-small on the group endpoint (hosted in Switzerland; the team confirmed on
         28 Nov 2026 that the research NDA allows item text to be sent to it). Needs AZURE_OPENAI_ENDPOINT and
         AZURE_OPENAI_API_KEY in analysis/.env. Paced under the endpoint's token-per-minute limit, retries on HTTP 429,
         and saves partial progress so an interrupted run resumes. 1536 dimensions, or fewer with --dims.
  e5     intfloat/multilingual-e5-small, run locally with sentence-transformers (weights download once). 384 dimensions.
  tfidf  character 3-5-gram TF-IDF + truncated SVD (64), local; unsupervised, as in 35_text.py.

Use
  from embeddings import item_texts, encode
  doc = item_texts(d)                                   # one text per view ('' when none)
  uniq, tid = np.unique(doc, return_inverse=True)       # view i -> row tid[i]
  U = encode(uniq, 'azure')                             # len(uniq) x D, float32

  python semantic_analysis/embeddings.py --check                  # settings + one call on a dummy string; sends no project data
  python semantic_analysis/embeddings.py --backend azure          # encode all unique item texts (about 1 h at 20k tokens/min)
  python semantic_analysis/embeddings.py --backend azure --text answers   # encode what learners typed
"""
import os, sys, ast, json, time, hashlib, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)


def _load_env():
    """Read analysis/.env like run.sh does; variables already set in the shell win."""
    p = os.path.join(ANALYSIS, '.env')
    if not os.path.exists(p): return
    for line in open(p):
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line: continue
        k, v = line.split('=', 1); k = k.strip(); v = v.strip().strip("'\"")
        if k in ('DATA_DIR', 'N3_DATA_DIR') and v and not os.path.isabs(v): v = os.path.join(ANALYSIS, v)
        if k and v: os.environ.setdefault(k, v)


_load_env()
sys.path.insert(0, os.path.join(ANALYSIS, 'scripts'))   # common.py, textfeat.py
from common import DATA, CLEAN          # noqa: E402  (after .env so CLEAN sees DATA_DIR)
from textfeat import item_text          # noqa: E402

MAX_CHARS = 20000                       # stays under the 8,191-token input limit in any language


def item_texts(d):
    """Learner-visible item text of each view of the person-period table d ('' when the view has no round text)."""
    need = set(d['round'].dropna().astype(str)); texts = {}
    with open(os.path.join(CLEAN, 'prod', 'activities.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            if r['round'] in need and r['round'] not in texts:
                ch = r.get('chunk')
                if isinstance(ch, str):
                    try: ch = ast.literal_eval(ch)
                    except Exception: pass
                texts[r['round']] = item_text(ch)
    rid = d['round'].astype(str).where(d['round'].notna(), '')
    return rid.map(lambda r: texts.get(r, '')).fillna('').values.astype(str)


def _ts(x):
    """Parse a timestamp string as UTC (NaT when missing or unreadable)."""
    import pandas as pd
    return pd.to_datetime(x, utc=True, errors='coerce', format='mixed')


EXIT_TOL_S = 2      # the exit event fires about 1 s before the server stamps the submitting click (92% of submissions within 2 s)


def answer_inputs(d, tol_s=EXIT_TOL_S):
    """What the learner typed on each view of d, and when, using only submissions made while the view was shown:
    from its display to its exit (d.ts) plus `tol_s` seconds.

    Returns a DataFrame aligned with d: `text` (open answers, fill-in-the-blank entries and questions to the tutor,
    joined by newlines; '' when none), `n_chars`, `n_words`, `t_submit_s` (seconds from display to the first submission
    on the view; NaN when none), `n_late` (submissions after exit + tol_s, left out to avoid leakage) and `n_early`
    (submissions stamped before this display, which belong to an earlier view of the same item)."""
    import pandas as pd
    need = set(d['round'].dropna().astype(str)); eng = {}
    with open(os.path.join(CLEAN, 'prod', 'activities.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            if r['round'] in need and r['round'] not in eng: eng[r['round']] = r.get('engagement') or []
    rid = d['round'].astype(str).where(d['round'].notna(), '').values
    exit_ts = pd.to_datetime(d['ts'], utc=True).values
    shown = _ts(d['display_ts']).values
    out = {'text': [], 't_submit_s': [], 'n_late': [], 'n_early': []}
    tol = np.timedelta64(int(tol_s * 1000), 'ms')
    for i, r in enumerate(rid):
        parts, first, late, early = [], None, 0, 0
        for g in eng.get(r, []):
            if not isinstance(g, dict) or not g.get('submitted_at'): continue
            t = _ts(g['submitted_at'])
            if pd.isna(t): continue
            t = t.to_datetime64()
            if t > exit_ts[i] + tol: late += 1; continue
            if not pd.isna(shown[i]) and t < shown[i]: early += 1; continue
            first = t if first is None or t < first else first
            me = g.get('modality_engagement') or {}
            if isinstance(me.get('answer'), str): parts.append(me['answer'])
            if isinstance(me.get('answers'), dict): parts.extend(v for v in me['answers'].values() if isinstance(v, str))
            if isinstance(me.get('questions'), list): parts.extend(v for v in me['questions'] if isinstance(v, str))
        txt = '\n'.join(p.strip() for p in parts if p and p.strip())
        out['text'].append(txt[:MAX_CHARS]); out['n_late'].append(late); out['n_early'].append(early)
        ok = first is not None and not pd.isna(shown[i])
        out['t_submit_s'].append((first - shown[i]) / np.timedelta64(1, 's') if ok else np.nan)
    A = pd.DataFrame(out, index=d.index)
    A['n_chars'] = A.text.str.len(); A['n_words'] = A.text.str.split().str.len().fillna(0).astype(int)
    return A


# ---------------------------------------------------------------- Azure OpenAI
def _azure_settings():
    s = {'endpoint': os.environ.get('AZURE_OPENAI_ENDPOINT', ''), 'key': os.environ.get('AZURE_OPENAI_API_KEY', ''),
         'deployment': os.environ.get('AZURE_OPENAI_EMBED_DEPLOYMENT', 'text-embedding-3-small'),
         'api_version': os.environ.get('AZURE_OPENAI_API_VERSION', '2024-10-21'),
         'tpm': int(os.environ.get('AZURE_OPENAI_TPM', 20000))}
    missing = [n for n, k in (('AZURE_OPENAI_ENDPOINT', 'endpoint'), ('AZURE_OPENAI_API_KEY', 'key')) if not s[k]]
    if missing: raise RuntimeError(f"set {' and '.join(missing)} in analysis/.env (see .env.example)")
    return s


def _azure_client(s):
    from openai import AzureOpenAI
    return AzureOpenAI(azure_endpoint=s['endpoint'], api_key=s['key'], api_version=s['api_version'], max_retries=10)


def _azure_call(client, s, batch, dims):
    """One embeddings request; returns (vectors, tokens used). The client retries 429s with back-off."""
    kw = {'dimensions': dims} if dims else {}
    r = client.embeddings.create(model=s['deployment'], input=batch, **kw)
    return [e.embedding for e in sorted(r.data, key=lambda e: e.index)], r.usage.total_tokens


def _batches(texts, tok_budget, max_n=256):
    """Consecutive index ranges whose estimated tokens (chars / 3, a cautious guess) stay under tok_budget."""
    out, start, est = [], 0, 0
    for i, t in enumerate(texts):
        e = len(t) / 3 + 1
        if i > start and (est + e > tok_budget or i - start >= max_n):
            out.append((start, i)); start, est = i, 0
        est += e
    if start < len(texts): out.append((start, len(texts)))
    return out


def _encode_azure(texts, dims, partial_path, verbose=True, call=None, client=None, s=None):
    s = s or _azure_settings(); call = call or _azure_call
    client = client if client is not None else _azure_client(s)
    done = np.load(partial_path) if os.path.exists(partial_path) else None
    vecs = list(done) if done is not None else []
    if verbose and vecs: print(f'resuming after {len(vecs):,} of {len(texts):,} texts', flush=True)
    budget = max(1000, int(s['tpm'] * 0.4))           # per request: leaves room for the estimate being low
    todo = [(a, b) for a, b in _batches(texts, budget) if b > len(vecs)]
    t0, used = time.time(), 0
    for j, (a, b) in enumerate(todo):
        a = max(a, len(vecs)); t = time.time()
        v, tok = call(client, s, [x[:MAX_CHARS] for x in texts[a:b]], dims)
        vecs.extend(v); used += tok
        wait = tok / s['tpm'] * 60 * 1.05 - (time.time() - t)   # pace under the tokens-per-minute limit
        if (j + 1) % 10 == 0 or b == len(texts): np.save(partial_path, np.asarray(vecs, dtype=np.float32))
        if verbose and ((j + 1) % 10 == 0 or b == len(texts)):
            el = time.time() - t0; left = el / (b - todo[0][0]) * (len(texts) - b) if b > todo[0][0] else 0
            print(f'{b:,}/{len(texts):,} texts, {used:,} tokens, {el / 60:.0f} min so far, ~{left / 60:.0f} min left', flush=True)
        if wait > 0 and b < len(texts): time.sleep(wait)
    return np.asarray(vecs, dtype=np.float32)


# ---------------------------------------------------------------- local backends
def _encode_e5(texts, model='intfloat/multilingual-e5-small', prefix='query: '):
    import torch
    from sentence_transformers import SentenceTransformer
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    m = SentenceTransformer(model, device=dev)
    return np.asarray(m.encode([prefix + t for t in texts], batch_size=64, normalize_embeddings=True,
                               show_progress_bar=True), dtype=np.float32)


def _encode_tfidf(texts, k=64, seed=20271):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    V = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_features=30000,
                        sublinear_tf=True).fit_transform(texts)
    return TruncatedSVD(k, random_state=seed).fit_transform(V).astype(np.float32)


# ---------------------------------------------------------------- entry point
def cache_path(uniq, backend, dims=None):
    key = hashlib.sha1('\x1e'.join(uniq).encode()).hexdigest()[:10]
    return os.path.join(DATA, f"emb_{backend}{f'_d{dims}' if dims else ''}_{key}.npy")


def encode(uniq, backend='azure', dims=None, verbose=True):
    """Embedding matrix for the unique texts uniq (row i <-> uniq[i]); empty texts get zeros. Cached in DATA."""
    uniq = [str(t) for t in uniq]; path = cache_path(uniq, backend, dims)
    if os.path.exists(path): return np.load(path)
    nz = [i for i, t in enumerate(uniq) if t]; texts = [uniq[i] for i in nz]; t = time.time()
    if backend == 'azure': E = _encode_azure(texts, dims, path.replace('.npy', '.partial.npy'), verbose)
    elif backend == 'e5': E = _encode_e5(texts)
    elif backend == 'tfidf': E = _encode_tfidf(texts)
    else: raise ValueError(f'unknown backend {backend!r}')
    U = np.zeros((len(uniq), E.shape[1]), dtype=np.float32); U[nz] = E
    np.save(path, U)
    part = path.replace('.npy', '.partial.npy')
    if os.path.exists(part): os.remove(part)
    if verbose: print(f'{backend}: {len(texts):,} texts -> {U.shape[1]} dims in {(time.time() - t) / 60:.1f} min; '
                      f'cached as {os.path.basename(path)}', flush=True)
    return U


def check():
    """Settings and one request on a dummy string (no project data is sent)."""
    s = _azure_settings()
    print('endpoint:', s['endpoint'], '| deployment:', s['deployment'], '| api version:', s['api_version'],
          '| key: set' if s['key'] else '| key: missing')
    v, tok = _azure_call(_azure_client(s), s, ['hello world'], None)
    print(f'OK: 1 vector of {len(v[0])} numbers, {tok} tokens')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backend', choices=['azure', 'e5', 'tfidf'], default='azure')
    ap.add_argument('--dims', type=int, default=None, help='azure only: shorter vectors (e.g. 256)')
    ap.add_argument('--check', action='store_true', help='test the Azure settings with a dummy string, then stop')
    ap.add_argument('--text', choices=['items', 'answers'], default='items',
                    help='items: what the platform shows; answers: what learners typed (submitted before leaving the view)')
    a = ap.parse_args()
    if a.check: check(); sys.exit()
    from common import load
    d = load()
    doc = item_texts(d) if a.text == 'items' else answer_inputs(d).text.values.astype(str)
    uniq = np.unique(doc)
    print(f'{a.text}: {len(doc):,} views, {int((doc != "").sum()):,} with text, {int((uniq != "").sum()):,} unique texts', flush=True)
    U = encode(uniq, a.backend, a.dims)
    print('matrix:', U.shape)
