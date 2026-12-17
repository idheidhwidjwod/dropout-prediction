"""Package 1 slides as an editable PowerPoint deck, in the style of the WP2 deck (white, blue titles, grey notes).
Build: python make_figures.py && python make_pptx.py   (needs python-pptx). Writes p1_slides.pptx.
All numbers come from ../results/*.json and the share rerun of the paper; same content as p1_slides.tex plus p1d."""
import copy
from pathlib import Path
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / 'p1_slides.pptx'
FONT = 'Arial'
BLUE, TEXT, GREY, TINT, WHITE = (RGBColor.from_string(h) for h in ('2A78D6', '1F1F1F', '6B6B6B', 'EAF2FB', 'FFFFFF'))

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)
TITLE_ONLY = prs.slide_layouts[5]
BLANK = prs.slide_layouts[6]


# ---- text helpers ------------------------------------------------------------------------------------------------
def runs_of(item):
    """'text' or [('text', style), ...] with style in {None, 'up', 'b', 'i', 'grey'}."""
    return [(item, None)] if isinstance(item, str) else [(t, s) if isinstance(t, str) else t for t in item]


def style_run(run, size, style=None, color=TEXT, bold=False):
    f = run.font
    f.name, f.size, f.bold, f.color.rgb = FONT, Pt(size), bold, color
    if style == 'up': f.color.rgb, f.bold = BLUE, True
    elif style == 'b': f.bold = True
    elif style == 'i': f.italic = True
    elif style == 'grey': f.color.rgb = GREY


def textbox(slide, x, y, w, h, paras, size=16, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            bullet=False, gap=8, name=None):
    """paras: list of items (see runs_of). bullet=True gives each paragraph a round bullet."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if bullet:
            p.space_after = Pt(gap)
            pPr = p._p.get_or_add_pPr()
            pPr.set('marL', str(Inches(0.22))); pPr.set('indent', str(-Inches(0.22)))
            bu = etree.SubElement(pPr, qn('a:buFont')); bu.set('typeface', FONT)
            ch = etree.SubElement(pPr, qn('a:buChar')); ch.set('char', '•')
        for t, s in runs_of(item):
            r = p.add_run(); r.text = t
            style_run(r, size, s, color, bold)
    return tb


def no_style(shape):
    """Drop the theme style reference (no inherited shadow or outline)."""
    st = shape._element.find(qn('p:style'))
    if st is not None: shape._element.remove(st)


def slide_number(slide, n):
    tb = textbox(slide, 9.0, 5.2, 0.5, 0.3, [''], size=10, color=GREY, align=PP_ALIGN.RIGHT, name='Slide number')
    p = tb.text_frame.paragraphs[0]._p
    fld = etree.SubElement(p, qn('a:fld')); fld.set('id', '{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}'); fld.set('type', 'slidenum')
    rPr = etree.SubElement(fld, qn('a:rPr')); rPr.set('lang', 'en-US'); rPr.set('sz', '1000')
    fill = etree.SubElement(rPr, qn('a:solidFill')); c = etree.SubElement(fill, qn('a:srgbClr')); c.set('val', '6B6B6B')
    lat = etree.SubElement(rPr, qn('a:latin')); lat.set('typeface', FONT)
    t = etree.SubElement(fld, qn('a:t')); t.text = str(n)
    p.remove(p.find(qn('a:endParaRPr'))) if p.find(qn('a:endParaRPr')) is not None else None


COUNT = [0]


def new_slide(title, notes=None):
    COUNT[0] += 1
    s = prs.slides.add_slide(TITLE_ONLY)
    ph = s.shapes.title
    ph.left, ph.top, ph.width, ph.height = Inches(0.5), Inches(0.3), Inches(9.0), Inches(0.75)
    tf = ph.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = title; style_run(r, 26, color=BLUE, bold=True)
    slide_number(s, COUNT[0])
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(slide, items, x, y, w, h, size=15, gap=8, name='Bullets'):
    return textbox(slide, x, y, w, h, items, size=size, bullet=True, gap=gap, name=name)


def foot(slide, text, y=4.85, h=0.45):
    return textbox(slide, 0.5, y, 8.4, h, [text], size=11, color=GREY, name='Note')


def card(slide, x, y, w, h, head, items, name, size=15, chosen=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    no_style(sh); sh.name = f'{name} card'
    sh.adjustments[0] = 0.05
    sh.fill.solid(); sh.fill.fore_color.rgb = TINT
    if chosen: sh.line.color.rgb = BLUE; sh.line.width = Pt(2)
    else: sh.line.fill.background()
    textbox(slide, x + 0.25, y + 0.2, w - 0.5, 0.4, [head], size=17, color=BLUE, bold=True, name=f'{name} heading')
    bullets(slide, items, x + 0.25, y + 0.7, w - 0.5, h - 0.85, size=size, gap=6, name=f'{name} items')


def figure(slide, file, x, y, w, alt):
    pic = slide.shapes.add_picture(str(HERE / file), Inches(x), Inches(y), width=Inches(w))
    pic.name = alt
    pic._element.nvPicPr.cNvPr.set('descr', alt)
    return pic


def stat(slide, x, y, w, big, label, name):
    textbox(slide, x, y, w, 0.8, [big], size=40, color=BLUE, bold=True, name=f'{name} number')
    textbox(slide, x, y + 0.8, w, 0.55, [label], size=13, color=GREY, name=f'{name} label')


NO_STYLE_TABLE = '{2D5ABB26-0587-4C30-8999-92F81FD0307C}'


def _border(tcPr, tag, pt):
    ln = etree.SubElement(tcPr, qn(tag))
    if pt:
        ln.set('w', str(int(Pt(pt)))); f = etree.SubElement(ln, qn('a:solidFill'))
        c = etree.SubElement(f, qn('a:srgbClr')); c.set('val', '1F1F1F')
    else:
        ln.set('w', '0'); etree.SubElement(ln, qn('a:noFill'))


def table(slide, rows, x, y, col_w, row_h=0.36, size=14, groups=(), name='Table', left=1):
    """booktabs style: rule above and below the header, rule under the last row (and above rows in `groups`).
    Cells: 'text' or dict(text=..., bold=, color=, italic=)."""
    n, m = len(rows), len(rows[0])
    gf = slide.shapes.add_table(n, m, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * n))
    gf.name = name
    tbl = gf.table
    tbl.first_row = False; tbl.horz_banding = False
    tbl._tbl.tblPr.find(qn('a:tableStyleId')).text = NO_STYLE_TABLE
    for j, w in enumerate(col_w): tbl.columns[j].width = Inches(w)
    for i in range(n):
        tbl.rows[i].height = Inches(row_h)
        for j in range(m):
            c = rows[i][j]; c = c if isinstance(c, dict) else {'text': c}
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08); cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.background()
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j < left else PP_ALIGN.CENTER
            r = p.add_run(); r.text = c['text']
            style_run(r, size, 'i' if c.get('italic') else None, c.get('color', TEXT), bold=(i == 0 or c.get('bold', False)))
            tcPr = cell._tc.get_or_add_tcPr()
            for tag in ('a:lnL', 'a:lnR', 'a:lnT', 'a:lnB'):
                for old in tcPr.findall(qn(tag)): tcPr.remove(old)
            top = 1 if i == 0 else (0.5 if i in groups else 0)
            bottom = 0.5 if i == 0 else (1 if i == n - 1 else 0)
            # schema order inside tcPr: lnL, lnR, lnT, lnB, then fill
            fill = [e for e in tcPr if e.tag in (qn('a:noFill'), qn('a:solidFill'))]
            for e in fill: tcPr.remove(e)
            _border(tcPr, 'a:lnL', 0); _border(tcPr, 'a:lnR', 0); _border(tcPr, 'a:lnT', top); _border(tcPr, 'a:lnB', bottom)
            for e in fill: tcPr.append(e)
    return gf


# ---- 1. title ----------------------------------------------------------------------------------------------------
COUNT[0] += 1
s = prs.slides.add_slide(BLANK)
textbox(s, 0.6, 1.35, 8.8, 1.2, ['Does what learners type tell us they will leave?'], size=32, color=BLUE, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM, name='Title')
textbox(s, 0.6, 2.7, 8.8, 0.5, ['Typed answers and answer effort in the drop-off and return models'], size=18, color=BLUE,
        align=PP_ALIGN.CENTER, name='Subtitle')
textbox(s, 0.6, 3.55, 8.8, 0.9, ['Christophe Charbonnel', [('Team N3, CS-433 ML4Science', 'grey')]], size=14,
        align=PP_ALIGN.CENTER, name='Byline')

# ---- 2. the question ---------------------------------------------------------------------------------------------
s = new_slide('The question', 'Per view: after each exercise view, will the sitting end here? '
              'Then the same idea on Cécile\'s WP2 question: after a stopped sitting, will the learner come back?')
textbox(s, 0.5, 1.15, 9.0, 0.65, ['After each exercise view, the model predicts: will the learner stop the sitting here? '
                                  'Does what the learner typed into the exercise help?'], size=16, name='Lead')
card(s, 0.5, 1.85, 4.3, 2.85, 'Current model', [
    'Gradient boosting, 113 features',
    [('AUC ', None), ('.784', 'up'), (' (later period .778)', None)],
    'Random forest, same features: .783 (.774)',
    'Does not read what the learner typed'], 'Current model')
card(s, 5.2, 1.85, 4.3, 2.85, 'Our approach', [
    'Add the answer: its meaning or its effort',
    'Choose on earlier sittings, test on later ones',
    'Compare with the answers shuffled'], 'Our approach')
foot(s, '17,436 exercise views, 1,580 sitting ends, 535 learners. 2,180 views have a typed answer (310 learners).')

# ---- 3. three blocks ---------------------------------------------------------------------------------------------
s = new_slide('The new features')
card(s, 0.5, 1.25, 2.85, 2.5, 'Meaning', ['Text turned into 1,536 numbers (embedding)', 'Reduced to 32 numbers (PCA)'], 'Meaning')
card(s, 3.575, 1.25, 2.85, 2.5, 'Effort', ['Characters and words', 'Time to submit', 'Change since earlier in the sitting'], 'Effort')
card(s, 6.65, 1.25, 2.85, 2.5, 'Typed / submitted', ['Typed something', 'Submitted an answer'], 'Flags')
foot(s, 'All are known when the view closes: the model never sees the future. Answers are short (median 16 words).', 4.05)

# ---- 4. which current model --------------------------------------------------------------------------------------
s = new_slide('Which current model?')
table(s, [['Predicts when the view', 'AUC', 'Later period'],
          ['is shown (89 features)', '.754', '.758'],
          [dict(text='closes (113 features)', bold=True), dict(text='.784', bold=True, color=BLUE),
           dict(text='.778', bold=True, color=BLUE)]],
      0.5, 1.5, [2.7, 0.8, 1.3], row_h=0.42, size=15, name='Current models table')
textbox(s, 0.5, 3.05, 4.8, 0.6, ['Gradient boosting, 5-fold cross-validation by learner. Random forest in backup.'],
        size=11, color=GREY, name='Note')
textbox(s, 5.6, 1.4, 3.9, 0.75, ['An answer only exists once the view closes, so we compare with the second row.'],
        size=16, bold=True, name='Key point')
bullets(s, [[('Against the first row, “no answer” looks very predictive: ', None), ('16.5%', 'up'),
             (' of views without an answer end the sitting, ', None), ('6.5%', 'up'), (' with one', None)],
            'That only says the learner left: it is not a fair test'], 5.6, 2.45, 3.9, 2.2)

# ---- 5. later period, hazard -------------------------------------------------------------------------------------
s = new_slide('Later period: no gain in model performance')
figure(s, 'fig_hazard.png', 0.4, 1.05, 4.9, 'Forest plot of AUC gains on later sittings, will the sitting end after this view')
textbox(s, 5.6, 1.25, 3.9, 0.75, ['How the learner answers matters more than what they write.'], size=16, bold=True,
        name='Key point')
bullets(s, [[('Meaning: ', None), ('+.001', 'up'), (' and ', None), ('+.002', 'up'), (', no gain', None)],
            [('Meaning + effort, random forest: ', None), ('+.013', 'up'), (', but shuffled answers give almost the same', None)],
            [('Typed / submitted: ', None), ('+.008', 'up'), (' for random forest only', None)]], 5.6, 2.2, 3.9, 2.4)
foot(s, 'Trained on earlier sittings, tested once on 5,175 later views (399 ends). Current model: .778 and .774.')

# ---- 6. next 3 views ---------------------------------------------------------------------------------------------
s = new_slide('Can we warn 3 views earlier?')
table(s, [['Later period, AUC', 'Gradient b.', 'Random f.'], ['Current model', '.636', '.661'], ['+ meaning', '.648', '.661'],
          ['+ meaning + effort', '.644', '.664'], ['+ typed / submitted', '.634', '.665']],
      0.5, 1.4, [2.3, 1.4, 1.3], row_h=0.42, size=15, name='Next 3 views table')
textbox(s, 0.5, 3.75, 5.0, 0.6, ['Views that do not end the sitting (15,856). Target: the sitting ends within the next 3 views.'],
        size=11, color=GREY, name='Note')
bullets(s, [[('Harder than the next view: the current model only reaches ', None), ('.636', 'up'), (' to ', None), ('.661', 'up')],
            [('Meaning, gradient boosting: ', None), ('+.011', 'up'), (', but shuffled answers give ', None), ('+.010', 'up')]],
        5.8, 1.45, 3.7, 3.0)

# ---- 7. return (p1d) ---------------------------------------------------------------------------------------------
s = new_slide('Coming back:',
              'Cécile\'s WP2 task: a sitting stopped before the end of the lesson; does the learner come back to it? '
              'Same rows, folds and baselines as WP2. All settings fixed before any result.')
stat(s, 0.5, 1.2, 2.0, '68%', 'come back after a sitting with a typed answer', 'With text')
stat(s, 2.7, 1.2, 2.0, '45%', 'come back after one without', 'Without text')
bullets(s, [[('Beyond Cécile\'s 11 features, typed text adds nothing: effort ', None), ('+.001', 'up'), (' / ', None),
             ('+.002', 'up'), (', meaning ', None), ('+.004', 'up'), (' / ', None), ('−.002', 'up')],
            'The later period agrees: every interval includes 0'], 0.5, 2.85, 4.3, 1.8)
figure(s, 'fig_return.png', 5.0, 1.05, 4.7, 'Forest plot of cross-validated AUC gains, will the learner come back to the lesson')

# ---- 8. what this means ------------------------------------------------------------------------------------------
s = new_slide('What this means')
points = ['What learners write does not, on its own, tell us they are about to leave, or that they will come back',
          'Skipping the answer is a small warning sign, and it needs no language model',
          'Learners who type come back more often, but their history and the sitting already tell us so',
          'To test the meaning again, we need many more typed answers: only 12% of views have one']
for i, t in enumerate(points):
    y = 1.3 + i * 0.85
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.5), Inches(y + 0.05), Inches(0.5), Inches(0.5))
    no_style(o); o.name = f'Point {i + 1} circle'
    o.fill.solid(); o.fill.fore_color.rgb = BLUE; o.line.fill.background()
    tf = o.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(i + 1); style_run(r, 16, color=WHITE, bold=True)
    textbox(s, 1.25, y, 8.25, 0.6, [t], size=16, anchor=MSO_ANCHOR.MIDDLE, name=f'Point {i + 1}')

# ---- backups -----------------------------------------------------------------------------------------------------
s = new_slide('Backup: how we tested')
bullets(s, ['Earlier sittings (before 1 Oct 2026): 12,261 views, 1,181 ends; 5-fold cross-validation by learner, to choose one version per question',
            'The choice is saved in a lock file before the test; changing it afterwards is refused or reported',
            'Later sittings: 5,175 views, 399 ends, tested once; same cut as the paper\'s temporal split',
            'Control: the same model with the answers shuffled between views; it keeps who typed, but breaks the link between text and view',
            [('A question passes if the gain over the current model and over the shuffled control both have a 95% interval above 0, for ', None),
             ('both', 'i'), (' models', None)],
            'Return question: Cécile\'s rows and folds, every setting fixed in advance, cross-validation as the test'],
        0.5, 1.2, 9.0, 3.5, size=14, gap=6)
foot(s, '95% intervals from 1,000 resamples of learners. The current models reproduce the paper\'s and Cécile\'s predictions exactly.')

s = new_slide('Backup: all results, later period')
table(s, [['Target', 'Added to the current model', 'Gradient boosting', 'Random forest'],
          ['Next view', 'meaning', '+.001 [−.010, +.012]', '+.002 [−.001, +.005]'],
          ['', 'meaning + effort', '+.002 [−.012, +.016]', '+.013 [+.003, +.024]'],
          ['', '   vs shuffled answers', '−.005 [−.016, +.006]', '+.002 [−.002, +.006]'],
          ['', 'typed / submitted', '+.006 [−.004, +.016]', '+.008 [+.002, +.015]'],
          ['Next 3 views', 'meaning', '+.011 [+.001, +.021]', '+.000 [−.004, +.004]'],
          ['', '   vs shuffled answers', '+.002 [−.007, +.011]', '−.002 [−.005, +.001]'],
          ['', 'meaning + effort', '+.008 [−.002, +.017]', '+.002 [−.002, +.006]'],
          ['', 'typed / submitted', '−.003 [−.008, +.003]', '+.004 [+.001, +.006]']],
      0.5, 1.15, [1.5, 2.7, 2.4, 2.4], row_h=0.33, size=13, groups=(5,), name='Later period results table', left=2)
foot(s, 'Gain in AUC over the current model [95% CI]; no question passes on both models. Current model: next view .778 / .774, '
        'next 3 views .636 / .661. Effort adds nothing beyond typed / submitted.', 4.4, 0.7)

s = new_slide('Backup: will they come back, all numbers')
table(s, [['Added to Cécile\'s model', 'Logit, CV', 'Boosting, CV', 'Logit, later', 'Boosting, later'],
          ['effort', '+.001 [−.008, +.009]', '+.002 [−.004, +.008]', '+.012 [−.003, +.032]', '+.005 [−.006, +.018]'],
          ['meaning', '+.004 [−.003, +.012]', '−.002 [−.009, +.005]', '−.010 [−.035, +.017]', '+.010 [−.013, +.032]'],
          ['meaning + effort', '+.003 [−.007, +.013]', '−.002 [−.009, +.006]', '−.000 [−.031, +.032]', '+.006 [−.016, +.028]']],
      0.5, 1.15, [1.8] * 5, row_h=0.4, size=12, name='Return results table')
bullets(s, ['Base: logit on Cécile\'s 11 features (.730 CV, .722 later) and boosting on the paper\'s features plus hers (.745, .760)',
            'In the logit fitted on all sittings the text blocks look significant (likelihood ratio p = .009 and .0008), but it does not carry over to prediction',
            'The text score points the wrong way out of fold (AUC .44 on sittings with text): noise from 1,536 numbers fitted on about 280 sittings'],
        0.5, 2.95, 9.0, 1.75, size=14, gap=6)
foot(s, 'Later period: 866 ends with 14 days of follow-up, cut on 23 Sep 2026, 260 in the test. Gain in AUC [95% CI].')

s = new_slide('Backup: current models, all numbers')
table(s, [['Current model', 'Shown: AUC', 'Shown: later', 'Closes: AUC', 'Closes: later'],
          ['Gradient boosting', '.754', '.758', '.784', '.778'], ['Random forest', '.761', '.758', '.783', '.774']],
      0.5, 1.4, [2.2, 1.7, 1.7, 1.7, 1.7], row_h=0.45, size=15, name='Current models, all numbers')
foot(s, '“Shown”: predicts when the view is shown (89 features). “Closes”: when it closes (113 features). AUC: 5-fold '
        'cross-validation by learner on all sittings, as in the paper (share data, 17,436 views). Later period: trained before '
        '1 Oct 2026, tested after. The “.754” in our project plan is the first column.', 3.0, 1.0)

s = new_slide('Backup: versions tried on earlier sittings')
table(s, [['Added to the current model', 'Gradient boosting', 'Random forest'],
          ['meaning, 16 numbers (PCA)', '+.003 [−.002, +.008]', '+.001 [−.002, +.003]'],
          [dict(text='meaning, 32 numbers (PCA), chosen', italic=True), '+.003 [−.002, +.007]', '+.002 [−.000, +.003]'],
          ['meaning, one risk score (logistic)', '+.000 [−.002, +.003]', '−.000 [−.002, +.001]'],
          ['typed / submitted', '+.011 [+.004, +.017]', '+.007 [+.004, +.011]'],
          ['effort (7 measures)', '+.010 [+.003, +.017]', '+.009 [+.004, +.014]'],
          ['meaning (32) + effort', '+.012 [+.004, +.020]', '+.009 [+.004, +.014]']],
      0.5, 1.15, [3.8, 2.6, 2.6], row_h=0.36, size=14, name='Development table')
foot(s, 'Gain in AUC over the current model (.780 / .785 on earlier sittings), 5-fold cross-validation by learner. '
        'Every gain comes from typed / submitted, so it was added as a third question before the test.', 4.1, 0.7)

s = new_slide('Backup: where the typed answers come from')
bullets(s, ['Free-text fields of the activity log, joined per view',
            'An answer counts for a view if it was sent between display and 2 s after the view closed (92% are sent in the last 2 s)',
            '2,157 different texts, turned into numbers with OpenAI text-embedding-3-small on the group\'s Azure endpoint in Switzerland (approved on 8 Dec 2026)',
            'Views without a typed answer get zeros; for the return question, answers are averaged over the sitting'],
        0.5, 1.2, 9.0, 3.3, size=16, gap=10)
foot(s, 'No answer is quoted in these slides: all numbers are aggregates.')

# ---- backup: how we chose the embedding -------------------------------------------------------------------------------
s = new_slide('Backup: how we chose the embedding',
              'Three ways to turn text into numbers. The model was fixed before any result; only how to feed it to '
              'the trees was chosen on earlier sittings.')
card(s, 0.5, 1.15, 2.85, 2.75, 'Paper: TF-IDF', [
    'Counts 3 to 5-letter chunks of text',
    'Captures wording, not meaning',
    [('Paper result: ', None), ('+.005', 'up'), (', no evidence', None)]], 'TF-IDF', size=14)
card(s, 3.575, 1.15, 2.85, 2.75, 'Small local model', [
    'e5-small: 384 numbers',
    'Learns meaning from pairs of similar sentences',
    'Runs on a laptop; kept as an alternative'], 'e5', size=14)
card(s, 6.65, 1.15, 2.85, 2.75, 'Chosen: Azure', [
    'text-embedding-3-small: 1,536 numbers',
    'Larger model, better at meaning',
    'Group endpoint in Switzerland, allowed by the NDA'], 'Azure', size=14, chosen=True)
bullets(s, [[('Fixed ', None), ('before', 'b'), (' any result; each text encoded once and cached', None)],
            [('Then, on earlier sittings only: ', None), ('16', 'up'), (' (items) or ', None), ('32', 'up'),
             (' numbers (answers) after PCA; the whole vector lowered AUC by ', None), ('.013', 'up')]],
        0.5, 4.1, 9.0, 0.9, size=14, gap=4, name='How it was fixed')

prs.core_properties.title = 'Does what learners type tell us they will leave?'
prs.core_properties.author = 'Christophe Charbonnel'
prs.save(OUT)
print('wrote', OUT, '|', len(prs.slides), 'slides')
