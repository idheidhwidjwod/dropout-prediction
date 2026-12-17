"""Checks: (1) regenerating macros gives identical output; (2) every macro used in the paper is defined;
(3) no hand-typed numbers in the section text (digits outside macros, citations, labels and layout commands)."""
import os, re, subprocess, sys, tempfile, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PAPER = os.path.join(ROOT, '..', 'paper')
tmp = tempfile.mktemp(suffix='.tex')
subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', '60_macros.py')], env={**os.environ, 'MACRO_OUT': tmp}, check=True, capture_output=True)
a = open(tmp).read(); b = open(os.path.join(PAPER, 'macros.tex')).read()
ok = True
if a != b: print('FAIL: regenerated macros differ'); ok = False
defined = set(re.findall(r'\\newcommand\{\\(\w+)\}', b))
tex = ''.join(open(f).read() for f in [os.path.join(PAPER, 'main.tex')] + sorted(glob.glob(os.path.join(PAPER, 'sections', '*.tex'))))
used = set(re.findall(r'\\([A-Za-z]+)', tex))
cand = {u for u in used if u in defined}
unused = defined - cand
print(f'{len(defined)} macros defined, {len(cand)} used in the paper, {len(unused)} unused')
# undefined: names that look like ours (camelCase starting with known prefixes) but are not defined
pref = ('auc', 'perm', 'abl', 'haz', 'n', 'pct', 'ret', 'val', 'rv', 'med', 'share', 'brier', 'ibs', 'cal', 'd', 'gain', 'match', 'fold')
known_latex = set(re.findall(r'\\([A-Za-z]+)', open(os.path.join(PAPER, 'main.tex')).read()))
for f in sorted(glob.glob(os.path.join(PAPER, 'sections', '*.tex'))):
    s = open(f).read()
    for name in re.findall(r'\\([a-z]+[A-Z]\w*)', s):
        if name not in defined: print('UNDEFINED', os.path.basename(f), name); ok = False
    body = re.sub(r'(?<!\\)%.*', '', s)
    # alt text (\Description) is exempt: it states axis ranges read off the rendered figure (listed in NOTES.md)
    while '\\Description{' in body:
        i = body.index('\\Description{'); j = i + len('\\Description{'); depth = 1
        while depth: depth += {'{': 1, '}': -1}.get(body[j], 0); j += 1
        body = body[:i] + body[j:]
    body = re.sub(r'\\setlength\{[^}]*\}\{[^}]*\}', '', body)
    body = re.sub(r'\\(cite|ref|label|includegraphics|begin|end|autoref|Description|url|textwidth|hspace|vspace|linewidth|columnwidth)\*?(\[[^\]]*\])?\{[^}]*\}', '', body)
    body = re.sub(r'\[[0-9.]*\\(columnwidth|linewidth|textwidth)\]', '', body)
    body = re.sub(r'width=[0-9.]*\\(columnwidth|linewidth|textwidth)', '', body)
    for m in re.finditer(r'(?<![\\\w])\d+(?:\.\d+)?', body):
        ctx = body[max(0, m.start() - 30):m.end() + 10].replace('\n', ' ')
        print('DIGIT', os.path.basename(f), repr(ctx)); ok = False
print('OK' if ok else 'CHECK FAILED'); sys.exit(0 if ok else 1)
