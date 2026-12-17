"""Write LaTeX tables for the package 1 appendix from the result JSONs (aggregates only).
Usage (from the repo root): python paper/course/make_p1_tables.py .  -> <repo>/paper/course/p1_tables.tex"""
import json, math, os, re, sys

REPO = sys.argv[1]
R = os.path.join(REPO, 'analysis/semantic_analysis/results')
sys.path.insert(0, os.path.join(REPO, 'analysis/semantic_analysis'))
J = lambda f: json.load(open(os.path.join(R, f)))


def n(x, d=3):
    s = f'{x:+.{d}f}'.replace('0.', '.', 1)
    return '-.000' if s == '-.000' else s


def ci(x):
    return f"\\pci{{{n(x['d'])}}}{{{n(x['lo'])}}}{{{n(x['hi'])}}}"


def d_only(x):
    return f"${n(x['d'])}$" if isinstance(x, dict) else '--'


def esc(s):
    s = re.sub(r"'([^']*)'", r"`\1'", s)
    return s.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


out = []
P = out.append

# ---------------------------------------------------------------- development tables (p1, p1b, p1c)
NAMES = {'emb_K16': 'PCA 16', 'emb_K32': 'PCA 32', 'lesson_K16': 'lesson mean, PCA 16',
         'lesson+emb_K16': 'lesson + item, PCA 16', 'score_C0.01': 'score, $C=0.01$', 'score_C0.1': 'score, $C=0.1$',
         'nnscore_H16': 'NN score, 16 units', 'nnscore_H64': 'NN score, 64 units', 'full': 'all 1,536 numbers',
         'flags': 'typed / submitted flags', 'effort': 'effort (7 columns)'}


def vname(v):
    if v.endswith('+effort'):
        return NAMES[v[:-7]] + ' + effort'
    return NAMES[v]


for f, lab, cap in [
        ('p1_item_meaning_azure.json', 'p1:tab-dev-item',
         'Item meaning, development (sittings before the time cut, learner-grouped 5-fold CV, display-time base). '
         '$\\Delta$AUC versus the base with 95\\% interval, and versus the same version with shuffled text.'),
        ('p1b_answer_meaning_answers_azure.json', 'p1:tab-dev-answers',
         'Learner answers, development (exit-time base). Same layout as Table~\\ref{p1:tab-dev-item}.'),
        ('p1c_next3_azure.json', 'p1:tab-dev-next3',
         'Quit within the next 3 views, development. Same layout as Table~\\ref{p1:tab-dev-item}.')]:
    d = J(f)
    rows = {}
    for r in d['development']:
        rows.setdefault(r['version'], {})[r['model']] = r
    P('\\begin{table*}[!htbp]\n\\centering\n\\scriptsize')
    P(f'\\caption{{{cap}}}\n\\label{{{lab}}}')
    P('\\begin{tabular}{@{}lcccccc@{}}\n\\toprule')
    P(' & \\multicolumn{3}{c}{Gradient boosting} & \\multicolumn{3}{c}{Random forest} \\\\')
    P('\\cmidrule(lr){2-4}\\cmidrule(l){5-7}')
    P('Version & AUC & vs base & vs shuffled & AUC & vs base & vs shuffled \\\\\n\\midrule')
    for v, m in rows.items():
        cells = []
        for mod in ('GB', 'RF'):
            r = m[mod]
            cells += [f"{r['dev AUC']:.3f}".lstrip('0'), ci(r['vs base']), d_only(r.get('vs shuffled'))]
        P(f"{vname(v)} & " + ' & '.join(cells) + ' \\\\')
    P('\\bottomrule\n\\end{tabular}')
    P('\\smallskip\n\n\\raggedright Chosen and locked: ' + ', '.join(f"\\texttt{{{c['final'].replace('_', '\\_')}}}"
                                                               for c in d['final_choice']) + '.')
    P('\\end{table*}\n')

# ---------------------------------------------------------------- final tests p1b / p1c
for f, lab, cap in [
        ('p1b_answer_meaning_answers_azure.json', 'p1:tab-final-answers',
         'Learner answers, final test on later sittings (5,175 views, 399 ends). Exit-time base AUC: GB .778, RF .774.'),
        ('p1c_next3_azure.json', 'p1:tab-final-next3',
         'Quit within the next 3 views, final test on later sittings (4,776 views, 797 positives). Base AUC: GB .636, RF .661.')]:
    d = J(f)['final_test']
    P('\\begin{table*}[!htbp]\n\\centering\n\\scriptsize')
    P(f'\\caption{{{cap}}}\n\\label{{{lab}}}')
    P('\\begin{tabular}{@{}llcccc@{}}\n\\toprule')
    P('Model & Question & AUC & vs base & vs shuffled & shuffled vs base \\\\\n\\midrule')
    for mod in ('GB', 'RF'):
        for q in ('answer meaning', 'answer meaning + effort', 'flags (typed / submitted)'):
            r = d[mod][q]
            P(f"{mod} & {q} & {r['auc']:.3f} & {ci(r['vs base'])} & "
              f"{ci(r['vs shuffled']) if 'vs shuffled' in r else '--'} & "
              f"{ci(r['shuffled vs base']) if 'shuffled vs base' in r else '--'} \\\\")
        for q in ('effort alone vs base', 'meaning + effort vs effort alone', 'effort alone vs flags'):
            P(f"{mod} & {q} & & {ci(d[mod][q])} & & \\\\")
        if mod == 'GB':
            P('\\midrule')
    P('\\bottomrule\n\\end{tabular}\n\\end{table*}\n')

# ---------------------------------------------------------------- p1d
d = J('p1d_return_azure.json')
P('\\begin{table*}[!htbp]\n\\centering\n\\scriptsize')
P('\\caption{Return after a stopped sitting (1,023 ends, 406 learners). Cross-validation (WP2 folds) is the test; '
  f"the later period (train {d['temporal']['n_train']}, test {d['temporal']['n_test']} ends) a confirmation. "
  'Base AUC, CV: logit .730, GB .745; later period: logit .722, GB .760.}')
P('\\label{p1:tab-return}')
P('\\begin{tabular}{@{}llccccc@{}}\n\\toprule')
P(' & & \\multicolumn{3}{c}{Cross-validation} & \\multicolumn{2}{c}{Later period} \\\\')
P('\\cmidrule(lr){3-5}\\cmidrule(l){6-7}')
P('Model & Block & vs base & vs shuffled & shuffled vs base & vs base & vs shuffled \\\\\n\\midrule')
for mod in ('logit', 'GB'):
    for b in ('effort', 'meaning', 'meaning + effort'):
        c, t = d['cv'][mod][b], d['temporal'][mod][b]
        P(f"{mod} & {b} & {ci(c['vs base'])} & {ci(c['vs shuffled'])} & {ci(c['shuffled vs base'])} & "
          f"{ci(t['vs base'])} & {ci(t['vs shuffled'])} \\\\")
    if mod == 'logit':
        P('\\midrule')
P('\\bottomrule\n\\end{tabular}\n\\end{table*}\n')

# full-sample likelihood-ratio tests
P('\\begin{table}[!htbp]\n\\centering\n\\scriptsize')
P('\\caption{Return: full-sample logit, WP2\'s 11 features plus each text block. Likelihood-ratio test and '
  'learner-clustered Wald test (in-sample association, not prediction).}')
P('\\label{p1:tab-lr}')
P('\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nBlock & df & LR $p$ & Wald $p$ & AIC (base 1232.5) \\\\\n\\midrule')
for b, v in d['lr_tests'].items():
    P(f"{b} & {v['df']} & {v['p (LR)']:.4f} & {v['p (Wald)']:.4f} & {v['AIC with']:.1f} \\\\")
P('\\bottomrule\n\\end{tabular}\n\\end{table}\n')

# ---------------------------------------------------------------- p1e codebook
import llm_ratings as L  # noqa: E402  (only the frozen codebook is read; nothing is called)
rep = J('llm_ratings_report_gemini-4-neon_f30a252d4d.json')
P('\\begin{table*}[!htbp]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}')
P('\\caption{The 48-rating codebook (frozen before any call), with the pilot agreement between Gemini~4~Neon and '
  'Gemini~3.5~Flash (200 answers, 200 items; quadratic-weighted $\\kappa$ for 1--5 scales, Cohen\'s $\\kappa$ for 0/1 '
  'flags), the share of the most common value over all rated units, and the decision of the pre-declared rules. '
  '``--\'\': $\\kappa$ undefined (no variation in the pilot); ``rare\'\': fewer than 5 positives in the pilot, judged '
  'by the 98\\% rule only. A--F rate the typed answer (2,179 units), G the item (14,117 units).}')
P('\\label{p1:tab-codebook}')
P('\\begin{tabular}{@{}llp{7.8cm}cccl@{}}\n\\toprule')
P('Rating & Fam. & Definition given to the model & Scale & $\\kappa$ & Top value & Decision \\\\\n\\midrule')
fam_prev = None
for rid, fam, scale, dfn in L.CODEBOOK:
    v = rep['ratings'][rid]; k = v['pilot']['kappa']
    pos = v['pilot'].get('positives_both_models')
    rare = scale == 2 and pos is not None and pos < rep['rules']['rare_min']
    ks = '--' if (k is None or (isinstance(k, float) and math.isnan(k))) else (f'{k:.3f}' if k < 0.40 <= round(k, 2) else f'{k:.2f}')
    if rare:
        ks += ' (rare)'
    if v['kept']:
        dec = 'kept'
    else:
        why = []
        for w in v['dropped_because']:
            if w.startswith('pilot kappa') and not rare:
                why.append('$\\kappa$ undefined' if ks.startswith('--') else '$\\kappa<0.40$')
            elif w.startswith('most common'):
                why.append('$>98\\%$')
        dec = 'dropped: ' + ', '.join(why)
    if fam_prev and fam != fam_prev:
        P('\\midrule')
    fam_prev = fam
    sc = '1--5' if scale == 5 else '0/1'
    nul = ' (may be null)' if rid in L.NULLABLE else ''
    P(f"{rid.replace('_', chr(92) + '_')} & {fam} & {esc(dfn)}{nul} & {sc} & {ks} & "
      f"{100 * v['most_common_share']:.1f}\\% & {dec} \\\\")
P('\\bottomrule\n\\end{tabular}\n\\end{table*}\n')

# ---------------------------------------------------------------- p1e results
e = J('p1e_llm_ratings_gemini-4-neon_f30a252d4d.json')
P('\\begin{table*}[!htbp]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{2pt}')
P('\\caption{LLM ratings added to the baselines. Drop-off: final test on later sittings (answer blocks on the exit-time '
  'base, GB .778 / RF .774; item block on the display-time base, GB .758 / RF .758). Return: cross-validation '
  '(base logit .730, GB .745) and later period (logit .722, GB .760). $\\Delta$AUC versus base with 95\\% interval; '
  'in brackets below, versus the same block with shuffled ratings.}')
P('\\label{p1:tab-llm-results}')
P('\\begin{tabular}{@{}lcccccc@{}}\n\\toprule')
P(' & \\multicolumn{2}{c}{Drop-off, later sittings} & \\multicolumn{2}{c}{Return, cross-validation} '
  '& \\multicolumn{2}{c}{Return, later period} \\\\')
P('\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}')
P('Block (ratings) & GB & RF & logit & GB & logit & GB \\\\\n\\midrule')
for b, cols in e['blocks'].items():
    top, bot = [], []
    for sec, mod in (('hazard', 'GB'), ('hazard', 'RF'), ('return_cv', 'logit'), ('return_cv', 'GB'),
                     ('return_later', 'logit'), ('return_later', 'GB')):
        r = e[sec][mod][b]
        top.append(ci(r['vs base'])); bot.append(f"({d_only(r['vs shuffled'])})")
    short = {'B effort and engagement': 'B effort', 'D understanding': 'D understanding', 'F form': 'F form',
             'answers (A-F)': 'all answer', 'question (G)': 'G item', 'all (A-G)': 'all'}[b]
    P(f"{short} ({len(cols)}) & " + ' & '.join(top) + ' \\\\')
    P(' & ' + ' & '.join(bot) + ' \\\\[2pt]')
P('\\bottomrule\n\\end{tabular}\n\\end{table*}\n')

dst = os.path.join(REPO, 'paper/course/p1_tables.tex')
open(dst, 'w').write('% Generated by make_p1_tables.py from analysis/semantic_analysis/results/*.json. Do not edit by hand.\n'
                     '\\providecommand{\\pci}[3]{$#1$\\,[$#2$,\\,$#3$]}\n\n' + '\n'.join(out))
print('wrote', dst, len(out), 'lines')
