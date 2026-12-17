"""Package 1 -> E15 bridge: write the answer embeddings in the form scripts/51_prev_answer.py reads.

Package 1 caches one embedding per distinct typed text (embeddings.py, `--text answers`). E15 needs one row per view
with a typed answer, plus where that view sits. This script builds the typed answers exactly as p1b_answer_meaning does
(answer_inputs, 2-second exit tolerance), reads the cached matrix and writes, to ANSWER_EMB_DIR
(default analysis/data/answer_emb, git-ignored):

  embeddings.npy   float32, one row per view with a typed answer, in the order of the view table (load())
  views.csv        row, sitting, k, t_submit_s   (row i of embeddings.npy; seconds from display to first submission)

No text is written or printed, and the API is never called: if the cache is missing the script stops and says how to
make it. Embeddings can be inverted to text, so the output folder must stay outside the tracked repository.

  python semantic_analysis/export_answer_emb.py              # run.sh calls this just before E15
  python semantic_analysis/export_answer_emb.py --out DIR
"""
import os, sys, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts')); sys.path.insert(0, HERE)
import embeddings as EMB          # reads analysis/.env first, so DATA_DIR is set before common is imported
from common import load, DATA

EXIT_TOL_S = 2                    # as in p1b_answer_meaning


def export(out, backend='azure'):
    repo, data = os.path.realpath(os.path.join(HERE, '..', '..')), os.path.realpath(DATA)
    o = os.path.realpath(out)
    if o.startswith(repo + os.sep) and not o.startswith(data + os.sep):
        sys.exit(f'refusing to write embeddings inside the repository outside {os.path.relpath(DATA)}: {out}')
    d = load()
    A = EMB.answer_inputs(d, tol_s=EXIT_TOL_S)
    doc = A.text.values.astype(str); idx = np.where(doc != '')[0]
    uniq, tid = np.unique(doc, return_inverse=True)
    path = EMB.cache_path(list(uniq), backend)
    if not os.path.exists(path):
        sys.exit(f'{os.path.basename(path)} not found: run `python semantic_analysis/embeddings.py --backend {backend} '
                 f'--text answers` first (this script never calls the API)')
    U = np.load(path)
    assert U.shape[0] == len(uniq) and np.isfinite(U).all()
    E = U[tid[idx]].astype(np.float32)
    V = pd.DataFrame({'row': np.arange(len(idx)), 'sitting': d['sitting'].values[idx],
                      'k': d['k'].values[idx].astype(int), 't_submit_s': A['t_submit_s'].values[idx]})
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, 'embeddings.npy'), E, allow_pickle=False)
    V.to_csv(os.path.join(out, 'views.csv'), index=False)
    print(f'{len(idx):,} views with a typed answer ({int((uniq != "").sum()):,} distinct texts, {backend}) x '
          f'{E.shape[1]} numbers; {int(V.t_submit_s.notna().sum()):,} with a submit time -> {os.path.relpath(out)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.environ.get('ANSWER_EMB_DIR') or os.path.join(DATA, 'answer_emb'))
    ap.add_argument('--backend', choices=['azure', 'e5', 'tfidf'], default='azure')
    a = ap.parse_args()
    export(a.out, a.backend)
