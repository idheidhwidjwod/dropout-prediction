"""Figures for the package 1 slides (WP2 style): test-period gain in AUC for each locked question, read from
../results/*.json (p1d: cross-validation, the others: later period). Filled dot: 95% interval excludes 0; hollow: includes 0."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
BLUE = '#2A78D6'
RES = {'hazard': HERE.parent / 'results' / 'p1b_answer_meaning_answers_azure.json',
       'next3': HERE.parent / 'results' / 'p1c_next3_azure.json',
       'return': HERE.parent / 'results' / 'p1d_return_azure.json'}
ROWS = [('flags (typed / submitted)', 'Typed / submitted'),
        ('answer meaning + effort', 'Meaning + effort'),
        ('answer meaning', 'Meaning')]
# p1d (return after a stopped sitting): cross-validation, Cécile's logit and boosting as the current models
ROWS_RETURN = [('meaning + effort', 'Meaning + effort'), ('meaning', 'Meaning'), ('effort', 'Effort')]


def forest(target, title, out, xlabel='Gain in AUC over the current model'):
    if target == 'return':
        ft, rows, models = json.loads(RES[target].read_text())['cv'], ROWS_RETURN, (('logit', 'logit'), ('GB', 'boosting'))
    else:
        ft, rows, models = json.loads(RES[target].read_text())['final_test'], ROWS, (('RF', 'forest'), ('GB', 'boosting'))
    fig, ax = plt.subplots(figsize=(3.6, 2.75))
    labels, y = [], 0
    for key, lab in rows:
        for m, name in models:
            r = ft[m][key]['vs base']
            excl = r['lo'] > 0 or r['hi'] < 0
            ax.plot([r['lo'], r['hi']], [y, y], color=BLUE, lw=1.6)
            ax.plot(r['d'], y, 'o', ms=7, color=BLUE, mfc=BLUE if excl else 'white', mew=1.6)
            labels.append(f'{lab}, {name}')
            y += 1
        y += 0.6
    ys = [i + 0.6 * (i // 2) for i in range(len(labels))]
    ax.set_yticks(ys, labels, fontsize=8)
    ax.axvline(0, color='#999999', lw=1)
    ax.grid(axis='x', color='#dddddd', lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.02, 0.03)
    ax.set_xticks([-0.02, -0.01, 0, 0.01, 0.02, 0.03], ['−.02', '−.01', '0', '+.01', '+.02', '+.03'], fontsize=8)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_title(title, fontsize=9)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    h1, = ax.plot([], [], 'o', ms=7, color=BLUE, mfc=BLUE, label='95% CI excludes 0')
    h2, = ax.plot([], [], 'o', ms=7, color=BLUE, mfc='white', mew=1.6, label='95% CI includes 0')
    ax.legend(handles=[h1, h2], fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.25, -0.24), ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / out)
    png = HERE / out.replace('.pdf', '.png')
    fig.savefig(png, dpi=300, facecolor='white')   # for the .pptx
    Image.open(png).convert('RGB').save(png)      # no alpha channel: PowerPoint shows no tinted box around it
    plt.close(fig)


forest('hazard', 'Will the sitting end after this view?', 'fig_hazard.pdf')
forest('next3', 'Will it end within the next 3 views?', 'fig_next3.pdf')
forest('return', 'Will the learner come back?', 'fig_return.pdf',
       xlabel='Gain in AUC over Cécile\'s models')
print('wrote fig_hazard, fig_next3, fig_return (.pdf and .png)')
