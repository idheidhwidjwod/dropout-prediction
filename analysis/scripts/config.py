"""Paths for the pipeline, all configurable through environment variables (see analysis/.env.example).

DATA_DIR  root of the clean data layer (the folder that contains prod/ and posthog/). Required by the scripts that read
          raw clean-layer files (00_build.py, 40_rq3.py). The data is not part of this repository.
WORK_DIR  row-level intermediate tables written by the pipeline (person-period tables, sittings, predictions, SHAP
          arrays). Default: analysis/data/ (git-ignored). Never commit its contents.
OUT_DIR   aggregate outputs (JSON summaries, logs, stats.json). Default: analysis/output/.
PAPER_DIR LaTeX sources; figures and macros.tex are written here. Default: paper/.
No API keys or other secrets are read by the pipeline.
"""
import os

ANALYSIS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # <repo>/analysis
REPO = os.path.dirname(ANALYSIS)


def _dir(name, default):
    v = os.environ.get(name, '').strip()
    return os.path.abspath(os.path.expanduser(v)) if v else default


WORK_DIR = _dir('WORK_DIR', os.path.join(ANALYSIS, 'data'))
OUT_DIR = _dir('OUT_DIR', os.path.join(ANALYSIS, 'output'))
PAPER_DIR = _dir('PAPER_DIR', os.path.join(REPO, 'paper'))
FIG_DIR = os.path.join(PAPER_DIR, 'figures')


def data_dir():
    """Root of the clean data layer; fails with a clear message when DATA_DIR is not set or wrong."""
    v = os.environ.get('DATA_DIR', '').strip()
    if not v:
        raise SystemExit('DATA_DIR is not set: point it to the clean data layer root (the folder containing prod/ and '
                         'posthog/). See analysis/.env.example.')
    p = os.path.abspath(os.path.expanduser(v))
    if not (os.path.isdir(os.path.join(p, 'posthog')) and os.path.isdir(os.path.join(p, 'prod'))):
        raise SystemExit(f'DATA_DIR={p} does not contain posthog/ and prod/.')
    return p
