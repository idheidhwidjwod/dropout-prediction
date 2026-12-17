"""LLM ratings of what learners typed and of the items they saw, for package 1e (14 Dec 2026).

A Gemini model reads each typed answer (with the question it answers) and each item text, and fills in a fixed list of
48 ratings in 7 families (the codebook below, frozen before any result). The ratings become features that
`p1e_llm_ratings.ipynb` tests, family by family, in the drop-off (hazard) and return (WP2) models.

Units and calls
  answer unit   one unique (item text, typed answer) pair: 3 calls (affect+self, engagement+giving up, understanding+form)
  item unit     one unique item text, every view that has one: 1 call (family G)
Every reply is a JSON object checked against the codebook; a bad reply is retried, then recorded as failed.
Replies are cached in DATA (git-ignored) as JSON lines keyed by a hash of model, call, codebook version and text, so
an interrupted run resumes and no text is sent twice. The cache holds ratings only, never text.

Data rule
  Calls on project data refuse to run unless GEMINI_DATA_OK=1 is set in analysis/.env: set it only once the data provider has
  confirmed in writing that the research NDA allows learner answers and item texts to be sent to Google (Vertex AI).
  `--check` sends a made-up question and answer only.

Use (from analysis/, with GEMINI_KEY in analysis/.env)
  python semantic_analysis/llm_ratings.py --check              # settings + one call on made-up text; no project data
  python semantic_analysis/llm_ratings.py --dry-run            # counts of units and calls; sends nothing
  python semantic_analysis/llm_ratings.py --pilot              # 200 answers + 200 items, rated by both models -> agreement
  python semantic_analysis/llm_ratings.py --run                # every unit with the main model
  python semantic_analysis/llm_ratings.py --report             # pilot agreement + flatness -> which ratings are kept

  from llm_ratings import ratings_table
  R, keep = ratings_table(d)       # one row per view of d, one column per rating (NaN when no text), kept columns
"""
import os, sys, json, time, random, hashlib, argparse, threading, urllib.request, urllib.error
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import embeddings as EMB                         # noqa: E402  reads analysis/.env, sets DATA; item_texts, answer_inputs
from common import DATA                          # noqa: E402

CODEBOOK_VERSION = 'v1-2026-12-14'
BASE_URL = os.environ.get('GEMINI_BASE_URL',
                          'https://aiplatform.googleapis.com/v1/projects/YOUR-GCP-PROJECT/locations/global/')
MAIN_MODEL = os.environ.get('GEMINI_MODEL', 'gemini-4-neon')           # rates every unit
SECOND_MODEL = os.environ.get('GEMINI_MODEL_2', 'gemini-3.5-flash')    # pilot only: agreement check
MAX_Q, MAX_A = 4000, 4000                       # characters of item text / answer sent per call
PILOT_N = 200                                   # answer units and item units in the pilot
KAPPA_MIN = 0.40                                # pre-declared: a rating with pilot agreement below this is dropped
FLAT_MAX = 0.98                                 # pre-declared: a rating whose most common value covers more is dropped
RARE_MIN = 5                                    # flags with fewer positives in the pilot are judged by flatness only

# ---------------------------------------------------------------- codebook (frozen 14 Dec 2026, before any rating)
# (id, family, scale, definition). scale 5 = integer 1-5 (1 = not at all / very low, 5 = very strong / very high);
# scale 2 = 0/1 flag. "may be null" ratings are left empty when the text gives no basis to judge them.
CODEBOOK = [
    # A. emotion (answer)
    ('frustration', 'A', 5, 'frustration or anger expressed in the answer'),
    ('boredom', 'A', 5, 'boredom or indifference toward the task'),
    ('anxiety', 'A', 5, 'anxiety, stress or worry'),
    ('discouragement', 'A', 5, "discouragement or hopelessness (e.g. 'I will never get this')"),
    ('enthusiasm', 'A', 5, 'enthusiasm, enjoyment or interest'),
    ('sarcasm', 'A', 2, 'sarcasm or irony is present'),
    ('politeness', 'A', 5, 'politeness or friendliness of the tone'),
    # B. effort and engagement (answer)
    ('effort', 'B', 5, 'effort the learner visibly put into the answer'),
    ('seriousness', 'B', 5, 'the answer is a serious attempt (5) rather than a joke or nonsense (1)'),
    ('elaboration', 'B', 5, 'goes beyond the minimum the question asks for'),
    ('own_words', 'B', 5, 'written in the learner\'s own words (5) rather than copied, generic or template-like (1)'),
    ('rushed', 'B', 5, 'signs of rushing: typos, cut-off sentences, missing words'),
    ('personal_connection', 'B', 2, 'links the content to the learner\'s own life, work or examples'),
    ('curiosity', 'B', 2, 'asks a question back or shows wanting to know more'),
    # C. giving up and disengaging (answer)
    ('dont_know', 'C', 2, "says they do not know, or equivalent ('idk', '?', 'no idea')"),
    ('refusal', 'C', 2, "refuses or skips the task ('no', 'pass', 'skip')"),
    ('gibberish', 'C', 2, 'random characters or keyboard mashing'),
    ('placeholder', 'C', 2, "a placeholder typed only to move on ('.', 'a', 'ok', 'x')"),
    ('off_topic', 'C', 2, 'unrelated to the question'),
    ('complains_platform', 'C', 2, 'complains about the app, a bug, the course or the exercise itself'),
    ('asks_help', 'C', 2, 'asks for help or an explanation'),
    ('signals_stopping', 'C', 2, "signals stopping or leaving ('enough for today', 'bye', 'tired', 'later')"),
    # D. understanding (question + answer); may be null when the question has no right or wrong answer
    ('correctness', 'D', 5, 'how correct the answer is for the question (null if the question has no right answer)'),
    ('completeness', 'D', 5, 'how completely it answers every part of the question (null if not judgeable)'),
    ('misconception', 'D', 2, 'shows a misconception about the content (null if not judgeable)'),
    ('answers_other_question', 'D', 2, 'answers a different question than the one asked'),
    ('shows_reasoning', 'D', 5, 'shows reasoning or justification rather than a bare answer (null if not judgeable)'),
    ('hedging', 'D', 5, "hedging or uncertainty ('maybe', 'I think', 'not sure')"),
    ('overconfident_wrong', 'D', 2, 'states a wrong answer with confidence (null if not judgeable)'),
    # E. self-image and state (answer)
    ('negative_self_talk', 'E', 2, "negative talk about oneself ('I am bad at this', 'I am stupid')"),
    ('positive_self_talk', 'E', 2, 'pride or positive talk about oneself'),
    ('mentions_fatigue_time', 'E', 2, 'mentions fatigue, lack of time, time pressure or the time of day'),
    ('mentions_outside_life', 'E', 2, 'mentions life outside the course (work, family, school, health)'),
    ('states_goal', 'E', 2, 'states a goal or a reason for learning'),
    # F. form (answer)
    ('spelling_grammar', 'F', 5, 'quality of spelling and grammar'),
    ('fluency', 'F', 5, 'fluency in the language the learner writes in'),
    ('other_language', 'F', 2, 'written in a different language than the question'),
    ('shouting', 'F', 2, "capital letters or repeated punctuation used for emphasis ('!!!', 'WHY')"),
    ('emoji', 'F', 2, 'contains emoji or emoticons'),
    ('formality', 'F', 5, 'formality of the register (1 = very casual, 5 = very formal)'),
    # G. the question itself (item text only)
    ('difficulty', 'G', 5, 'how difficult the item is for a typical adult learner'),
    ('clarity', 'G', 5, 'how clear and unambiguous the item is'),
    ('cognitive_demand', 'G', 5, 'thinking demanded: 1 = recall, 3 = apply, 5 = create or evaluate'),
    ('reading_load', 'G', 5, 'amount and density of text to read'),
    ('expected_length', 'G', 5, 'length of the answer the item expects (1 = none or one click, 5 = several paragraphs)'),
    ('abstractness', 'G', 5, 'abstract (5) rather than concrete (1)'),
    ('fun', 'G', 5, 'how fun or engaging the item is'),
    ('personal_reflective', 'G', 2, 'asks the learner about themselves or to reflect on their own experience'),
]
FAMILY = {'A': 'emotion', 'B': 'effort and engagement', 'C': 'giving up and disengaging', 'D': 'understanding',
          'E': 'self-image and state', 'F': 'form', 'G': 'the question itself'}
CALLS = {'affect': 'AE', 'engagement': 'BC', 'understanding': 'DF', 'item': 'G'}   # call -> families it fills
NULLABLE = {'correctness', 'completeness', 'misconception', 'shows_reasoning', 'overconfident_wrong'}
SCALE = {r[0]: r[2] for r in CODEBOOK}
FAM_OF = {r[0]: r[1] for r in CODEBOOK}
ANSWER_IDS = [r[0] for r in CODEBOOK if r[1] != 'G']
ITEM_IDS = [r[0] for r in CODEBOOK if r[1] == 'G']
assert len(CODEBOOK) == 48 and len(set(SCALE)) == 48


def codebook_hash():
    return hashlib.sha1(json.dumps([CODEBOOK_VERSION, CODEBOOK, CALLS, sorted(NULLABLE)]).encode()).hexdigest()[:10]


def ids_of(call):
    return [r[0] for r in CODEBOOK if r[1] in CALLS[call]]


# ---------------------------------------------------------------- prompts
SYSTEM = ("You rate texts from an online learning platform for a research study on why learners stop. "
          "Judge only what is in the text; do not guess beyond it. The text may be in any language. "
          "Scales: integers 1-5 where 1 means not at all / very low and 5 means very strong / very high; "
          "flags: 1 if present, 0 if not. Use null only where a rating says it may be null. "
          "Reply with the JSON object only.")


def prompt(call, question, answer=None):
    lines = [f'- {i} ({"1-5" if SCALE[i] == 5 else "0/1"}{", may be null" if i in NULLABLE else ""}): {dfn}'
             for i, f, s, dfn in CODEBOOK if f in CALLS[call]]
    if call == 'item':
        head = ('Below is an item (a screen of a lesson: content, question or exercise) shown to adult learners. '
                'Rate the item itself.')
        body = f'<item>\n{question[:MAX_Q]}\n</item>'
    else:
        head = ('Below is an item shown to a learner and what the learner typed on it. Rate what the learner typed '
                '(use the item only as context).')
        body = f'<item>\n{question[:MAX_Q] or "(no item text available)"}\n</item>\n<learner_answer>\n{answer[:MAX_A]}\n</learner_answer>'
    return f'{head}\n\n{body}\n\nRatings:\n' + '\n'.join(lines)


def schema(call):
    props = {i: {'type': 'INTEGER', **({'nullable': True} if i in NULLABLE else {})} for i in ids_of(call)}
    return {'type': 'OBJECT', 'properties': props, 'required': ids_of(call), 'propertyOrdering': ids_of(call)}


def validate(call, r):
    """The reply as {id: int or None}, or raise ValueError."""
    if not isinstance(r, dict): raise ValueError('not an object')
    out = {}
    for i in ids_of(call):
        v = r.get(i)
        if v is None:
            if i in NULLABLE: out[i] = None; continue
            raise ValueError(f'{i} missing')
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v): raise ValueError(f'{i} not an integer')
        v = int(v); lo, hi = (1, 5) if SCALE[i] == 5 else (0, 1)
        if not lo <= v <= hi: raise ValueError(f'{i} out of range')
        out[i] = v
    return out


# ---------------------------------------------------------------- Gemini (Vertex AI, REST; no extra package needed)
def _key():
    k = os.environ.get('GEMINI_KEY', '')
    if not k: raise RuntimeError('set GEMINI_KEY in analysis/.env')
    return k


def call_gemini(model, call, question, answer=None, retries=6, timeout=120):
    """One rating call; returns (ratings dict, tokens used). Retries 429/5xx and invalid replies with back-off."""
    url = f"{BASE_URL.rstrip('/')}/publishers/google/models/{model}:generateContent"
    body = json.dumps({'systemInstruction': {'parts': [{'text': SYSTEM}]},
                       'contents': [{'role': 'user', 'parts': [{'text': prompt(call, question, answer)}]}],
                       'generationConfig': {'temperature': 0, 'responseMimeType': 'application/json',
                                            'responseSchema': schema(call)}}).encode()
    err = None
    for a in range(retries):
        req = urllib.request.Request(url, data=body, method='POST',
                                     headers={'Content-Type': 'application/json', 'x-goog-api-key': _key()})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as f: res = json.load(f)
            parts = res['candidates'][0]['content']['parts']
            txt = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
            return validate(call, json.loads(txt)), int(res.get('usageMetadata', {}).get('totalTokenCount', 0))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):     # a settings problem: do not retry; never echo the key
                raise RuntimeError(f'HTTP {e.code} from Gemini ({model}): {e.read()[:300].decode(errors="replace")}') from None
            err = f'HTTP {e.code}'
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as e:
            err = f'{type(e).__name__}: {str(e)[:100]}'
        time.sleep(min(60, 2 ** a + random.random()))
    raise RuntimeError(f'gave up after {retries} tries ({err})')


# ---------------------------------------------------------------- cache
def cache_path(model):
    return os.path.join(DATA, f'llm_ratings_{model}_{codebook_hash()}.jsonl')


def unit_key(model, call, question, answer=None):
    return hashlib.sha1('\x1e'.join([model, call, CODEBOOK_VERSION, question, answer or '']).encode()).hexdigest()[:16]


def load_cache(model):
    out = {}
    p = cache_path(model)
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line); out[r['k']] = r            # later lines win (a retried failure)
    return out


# ---------------------------------------------------------------- units
def units(d):
    """Per view of d: its item text, its typed answer, and the unique answer and item units."""
    q = EMB.item_texts(d); a = EMB.answer_inputs(d).text.values.astype(str)
    ans = sorted({(qi, ai) for qi, ai in zip(q, a) if ai})
    items = sorted({qi for qi in q if qi})
    return q, a, ans, items


def jobs(ans, items, calls=('affect', 'engagement', 'understanding', 'item')):
    J = [(c, qa[0], qa[1]) for qa in ans for c in calls if c != 'item']
    if 'item' in calls: J += [('item', qi, None) for qi in items]
    return J


def rate(model, J, workers=8, verbose=True):
    """Rate every job not yet in the cache; appends to the cache as replies arrive. Returns the cache."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if os.environ.get('GEMINI_DATA_OK') != '1':
        raise RuntimeError('GEMINI_DATA_OK=1 is not set in analysis/.env: set it only after the data provider confirms in writing '
                           'that the NDA allows sending learner answers and item texts to Google (Vertex AI)')
    cache = load_cache(model)
    todo = [j for j in J if cache.get(unit_key(model, *j), {}).get('r') is None]
    if verbose: print(f'{model}: {len(J):,} calls, {len(J) - len(todo):,} cached, {len(todo):,} to send', flush=True)
    lock = threading.Lock(); t0 = time.time(); tok = 0; fails = 0
    with open(cache_path(model), 'a') as f, ThreadPoolExecutor(workers) as ex:
        fut = {ex.submit(call_gemini, model, *j): j for j in todo}
        for i, ft in enumerate(as_completed(fut), 1):
            j = fut[ft]; k = unit_key(model, *j)
            try: r, t = ft.result(); rec = {'k': k, 'call': j[0], 'r': r, 'tok': t}; tok += t
            except RuntimeError as e:
                if str(e).startswith('HTTP'): ex.shutdown(cancel_futures=True); raise
                rec = {'k': k, 'call': j[0], 'r': None, 'err': str(e)[:200]}; fails += 1
            with lock: f.write(json.dumps(rec) + '\n'); f.flush(); cache[k] = rec
            if verbose and (i % 200 == 0 or i == len(todo)):
                el = time.time() - t0
                print(f'{i:,}/{len(todo):,} sent, {tok:,} tokens, {fails} failed, {el / 60:.1f} min, '
                      f'~{el / i * (len(todo) - i) / 60:.0f} min left', flush=True)
    return cache


# ---------------------------------------------------------------- agreement and flatness (no outcomes used)
def _kappa(a, b, quadratic):
    a = np.asarray(a); b = np.asarray(b)
    cats = np.union1d(a, b)
    if len(cats) < 2: return float('nan')
    ix = {c: i for i, c in enumerate(cats)}; k = len(cats)
    O = np.zeros((k, k))
    for x, z in zip(a, b): O[ix[x], ix[z]] += 1
    W = (np.subtract.outer(cats, cats) ** 2 / (cats.max() - cats.min()) ** 2) if quadratic else 1 - np.eye(k)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() > 0 else float('nan')


def pilot_sample(ans, items, n=PILOT_N, seed=20271):
    rng = random.Random(seed)
    return rng.sample(ans, min(n, len(ans))), rng.sample(items, min(n, len(items)))


def agreement(ans_s, items_s, models=(None, None)):
    """Per rating: kappa between the two models on the pilot sample (quadratic-weighted for 1-5, Cohen's for flags)."""
    m1, m2 = models[0] or MAIN_MODEL, models[1] or SECOND_MODEL
    c1, c2 = load_cache(m1), load_cache(m2); out = {}
    for call in CALLS:
        U = [(qi, None) for qi in items_s] if call == 'item' else ans_s
        for i in ids_of(call):
            a, b = [], []
            for qi, ai in U:
                r1 = c1.get(unit_key(m1, call, qi, ai), {}).get('r'); r2 = c2.get(unit_key(m2, call, qi, ai), {}).get('r')
                if r1 and r2 and r1.get(i) is not None and r2.get(i) is not None: a.append(r1[i]); b.append(r2[i])
            pos = int(sum(x > 0 for x in a) + sum(x > 0 for x in b)) if SCALE[i] == 2 else None
            out[i] = {'n': len(a), 'kappa': _kappa(a, b, SCALE[i] == 5) if a else float('nan'),
                      'exact_agreement': float(np.mean(np.array(a) == np.array(b))) if a else float('nan'),
                      'positives_both_models': pos}
    return out


def ratings_table(d, model=None, keep_path=None, fake=False, seed=20271):
    """One row per view of d, one column per rating: answer ratings where the learner typed, item ratings where the
    view has item text, NaN elsewhere (and where a rating was null or its call failed). Also returns the kept ids
    (from the --report file; all 48 when fake or when there is no report yet). fake=True: random ratings, to test the
    notebook's plumbing only, never a result."""
    import pandas as pd
    model = model or MAIN_MODEL
    q, a, ans, items = units(d); n = len(d)
    R = pd.DataFrame(np.nan, index=d.index, columns=[r[0] for r in CODEBOOK])
    if fake:
        rng = np.random.default_rng(seed)
        for i in R.columns:
            lo, hi = (1, 6) if SCALE[i] == 5 else (0, 2)
            v = rng.integers(lo, hi, n).astype(float)
            R[i] = np.where((a != '') if FAM_OF[i] != 'G' else (q != ''), v, np.nan)
        return R, list(R.columns)
    cache = load_cache(model); miss = 0
    for call in CALLS:
        cols = ids_of(call); vals = np.full((n, len(cols)), np.nan)
        memo = {}
        for v in range(n):
            if call == 'item':
                if not q[v]: continue
                k = unit_key(model, call, q[v])
            else:
                if not a[v]: continue
                k = unit_key(model, call, q[v], a[v])
            if k not in memo:
                rec = cache.get(k); memo[k] = None if rec is None else rec.get('r')
                miss += rec is None
            r = memo[k]
            if r: vals[v] = [np.nan if r.get(c) is None else r[c] for c in cols]
        R[cols] = vals
    if miss: raise RuntimeError(f'{miss:,} units are not rated yet: run `python semantic_analysis/llm_ratings.py --run`')
    kp = keep_path or os.path.join(HERE, 'results', f'llm_ratings_report_{model}_{codebook_hash()}.json')
    keep = json.load(open(kp))['kept'] if os.path.exists(kp) else list(R.columns)
    return R, keep


def report(d, model=None):
    """Pre-declared drop rules: pilot kappa < KAPPA_MIN (flags with < RARE_MIN positives: flatness only), or the most
    common value covering > FLAT_MAX of the rated units. Writes results/llm_ratings_report_<model>_<hash>.json."""
    model = model or MAIN_MODEL
    q, a, ans, items = units(d)
    ans_s, items_s = pilot_sample(ans, items)
    agr = agreement(ans_s, items_s, (model, SECOND_MODEL))
    cache = load_cache(model); rows = {}
    for call in CALLS:
        U = [(qi, None) for qi in items] if call == 'item' else ans
        recs = [cache.get(unit_key(model, call, qi, ai), {}).get('r') for qi, ai in U]
        for i in ids_of(call):
            v = np.array([r[i] for r in recs if r and r.get(i) is not None])
            top = float(np.bincount(v.astype(int)).max() / len(v)) if len(v) else float('nan')
            g = agr[i]; rare = SCALE[i] == 2 and (g['positives_both_models'] or 0) < RARE_MIN
            why = []
            if not rare and not (g['kappa'] >= KAPPA_MIN): why.append(f"pilot kappa {g['kappa']:.2f} < {KAPPA_MIN}")
            if not len(v) or top > FLAT_MAX: why.append(f'most common value {top:.1%} > {FLAT_MAX:.0%}')
            rows[i] = {'family': FAM_OF[i], 'scale': '1-5' if SCALE[i] == 5 else '0/1', 'rated_units': int(len(v)),
                       'units': len(U), 'failed': int(sum(r is None for r in recs)), 'null': int(sum(1 for r in recs if r and r.get(i) is None)),
                       'mean': float(v.mean()) if len(v) else float('nan'), 'most_common_share': top,
                       'pilot': g, 'pilot_rare_flag': rare, 'kept': not why, 'dropped_because': why}
    out = {'model': model, 'second_model': SECOND_MODEL, 'codebook': CODEBOOK_VERSION, 'codebook_hash': codebook_hash(),
           'rules': {'kappa_min': KAPPA_MIN, 'flat_max': FLAT_MAX, 'rare_min': RARE_MIN, 'pilot_n': PILOT_N},
           'units': {'answers': len(ans), 'items': len(items)}, 'ratings': rows,
           'kept': [i for i in rows if rows[i]['kept']], 'time': time.strftime('%Y-%m-%d %H:%M')}
    p = os.path.join(HERE, 'results', f'llm_ratings_report_{model}_{codebook_hash()}.json')
    json.dump(out, open(p, 'w'), indent=1, default=float)
    print(f"kept {len(out['kept'])} of {len(rows)} ratings; wrote {p}")
    for i, r in rows.items():
        if not r['kept']: print(f"  dropped {i} ({r['family']}): {'; '.join(r['dropped_because'])}")
    return out


def check(model=None):
    """Settings and one call on made-up text (no project data)."""
    model = model or MAIN_MODEL
    print('endpoint:', BASE_URL, '| model:', model, '| key:', 'set' if os.environ.get('GEMINI_KEY') else 'missing',
          '| project data allowed:', os.environ.get('GEMINI_DATA_OK') == '1', '| codebook', CODEBOOK_VERSION, codebook_hash())
    t = time.time()
    r, tok = call_gemini(model, 'affect', 'What is 7 x 8?', "56 i think?? this is the third time i try, so tired of this")
    print(f'OK in {time.time() - t:.1f} s, {tok} tokens:', r)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true', help='one call on made-up text; sends no project data')
    g.add_argument('--dry-run', action='store_true', help='count units and calls; sends nothing')
    g.add_argument('--pilot', action='store_true', help=f'{PILOT_N} answer + {PILOT_N} item units, both models')
    g.add_argument('--run', action='store_true', help='every unit with the main model')
    g.add_argument('--report', action='store_true', help='agreement + flatness -> kept ratings (no outcomes used)')
    ap.add_argument('--model', default=None, help=f'main model (default {MAIN_MODEL})')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.check: check(a.model); sys.exit()
    from common import load
    d = load(); q, ans_txt, ans, items = units(d)
    print(f'{len(d):,} views | {int((ans_txt != "").sum()):,} with typed text -> {len(ans):,} answer units | '
          f'{int((q != "").sum()):,} with item text -> {len(items):,} item units | codebook {CODEBOOK_VERSION} ({codebook_hash()})')
    if a.dry_run:
        J = jobs(ans, items); ch = sum(len(prompt(c, x, z)) for c, x, z in J)
        print(f'{len(J):,} calls for a full run (~{ch / 4 / 1e6:.1f} M input tokens); pilot: {2 * (3 + 1) * PILOT_N:,} calls')
        print('prompt template (affect call, placeholders only):\n' + prompt('affect', '<item text>', '<learner answer>'))
    elif a.pilot:
        ans_s, items_s = pilot_sample(ans, items)
        for m in (a.model or MAIN_MODEL, SECOND_MODEL): rate(m, jobs(ans_s, items_s), a.workers)
        agr = agreement(ans_s, items_s, (a.model, None))
        for i, r in agr.items():
            print(f"{i:24s} {FAM_OF[i]} n {r['n']:3d}  kappa {r['kappa']:+.2f}  exact {r['exact_agreement']:.0%}"
                  + (f"  positives {r['positives_both_models']}" if r['positives_both_models'] is not None else ''))
    elif a.run:
        rate(a.model or MAIN_MODEL, jobs(ans, items), a.workers)
    elif a.report:
        report(d, a.model)
