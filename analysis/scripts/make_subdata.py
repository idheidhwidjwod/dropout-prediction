"""Build this study's working tables from the Ariadne research share (or the full clean layer).

    DATA_DIR=/path/to/research-share/levelA_<date> python analysis/scripts/make_subdata.py [--all]

Runs the existing first step 00_build.py (person-period table and sittings -> $WORK_DIR). With --all it also runs the
three sensitivity builds of run.sh (10- and 60-minute sitting gaps, 7-day follow-up). Works with level A and B packages
(no learner free text is read).
"""
import os, re, subprocess, sys

SCRIPTS = os.path.dirname(os.path.abspath(__file__))


def share_root():
    v = os.environ.get('DATA_DIR', '').strip()
    if not v:
        sys.exit('DATA_DIR is not set: point it to the research-share folder (the one with DATA_CARD.md, prod/, posthog/).')
    p = os.path.abspath(os.path.expanduser(v))
    if not os.path.isdir(os.path.join(p, 'prod')):
        sys.exit(f'DATA_DIR={p} does not contain prod/; check the path.')
    return p


def share_level(root):
    """'A' or 'B' for a research-share package (from DATA_CARD.md); None for the full clean layer."""
    card = os.path.join(root, 'DATA_CARD.md')
    if not os.path.exists(card):
        return None
    m = re.search(r'level ([AB])\b', open(card, encoding='utf-8').readline())
    return m.group(1) if m else None


def missing(root, paths):
    return [p for p in paths if not os.path.exists(os.path.join(root, p))]


def run(script, extra_env=None):
    env = dict(os.environ, **(extra_env or {}))
    print(f'-> {script}' + (f' ({extra_env})' if extra_env else ''), flush=True)
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, script)], env=env, cwd=SCRIPTS)
    if r.returncode:
        sys.exit(f'{script} failed with exit code {r.returncode}')

def main():
    root = share_root(); lvl = share_level(root)
    print(f'DATA_DIR={root} (research share level {lvl or "n/a: full clean layer"})')
    need = ['posthog/events/chunk_exited.csv', 'posthog/learners.csv', 'posthog/person_lesson.csv',
            'prod/lesson_attempts.csv', 'prod/rounds.csv', 'prod/generations.csv', 'prod/activities.jsonl', 'prod/templates.csv']
    if missing(root, need): sys.exit(f'missing in DATA_DIR: {missing(root, need)}')
    run('00_build.py')
    if '--all' in sys.argv:
        for env in ({'GAP_MIN': '10', 'TAG': '_g10'}, {'GAP_MIN': '60', 'TAG': '_g60'}, {'FOLLOW_D': '7', 'TAG': '_f7'}):
            run('00_build.py', env)


if __name__ == '__main__':
    main()
