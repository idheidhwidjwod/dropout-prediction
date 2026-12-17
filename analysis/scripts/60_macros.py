"""Write paper/macros.tex (every printed number) and output/stats.json from the pipeline outputs."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
OUTF = os.environ.get('MACRO_OUT', os.path.join(ROOT, '..', 'paper', 'macros.tex'))
J = lambda f: json.load(open(os.path.join(OUTD, f)))
b = J('build.json'); ev = J('eval_rq1_display.json'); ex = J('eval_rq1_exit.json')
ab = J('eval_abandon_display.json'); pa = J('eval_pause_display.json')
dd = J('drivers_rq2_display.json'); dx = J('drivers_rq2_exit.json'); r3 = J('rq3.json'); se = J('sensitivity.json')
ts = J('temporal_split_display.json'); fr = J('figure_ranges.json'); tx = J('text_rq2.json'); dc = J('decision.json'); rc = J('review_checks.json')
d = load()
M = {}
def I(x): return f'{int(round(x)):,}'.replace(',', '{,}')
def F(x, n=2): return f'{x:.{n}f}'
def A(x): return f'{x:.3f}'.lstrip('0') if x < 1 else f'{x:.3f}'
def A2(x):
    x = 0.0 if abs(x) < 0.005 else x
    return f'{x:.2f}'.lstrip('0') if abs(x) < 1 else f'{x:.2f}'
def P(x, n=0): return f'{100 * x:.{n}f}\\%'
def PV(p): return '< .001' if p < 0.001 else ('= ' + f'{p:.3f}'.lstrip('0'))
def D(x):
    if abs(x) < 0.0005: return '.000'
    return ('+' if x >= 0 else '$-$') + f'{abs(x):.3f}'.lstrip('0')
# sample
M['nRawExits'] = I(b['raw_chunk_exits']); M['nExitsSession'] = I(b['with_session'])
M['nSessionsRaw'] = I(b['with_session_sessions']); M['nLearnersRaw'] = I(b['with_session_learners'])
ex_ = b['exclusions_rows']
M['nExclUnknown'] = I(ex_['learner_unknown']); M['nExclParticipant'] = I(ex_['research_participant'])
M['nExclStudyLesson'] = I(ex_['research_study_lesson']); M['nExclNoLesson'] = I(ex_['no_lesson_label'])
M['nMultiLearner'] = I(b['attempts_multi_learner'])
M['nViews'] = I(b['n_views']); M['nSittings'] = I(b['n_sittings']); M['nAttempts'] = I(b['n_attempts'])
M['nLearners'] = I(b['n_learners']); M['nLessons'] = I(b['n_lessons'])
f0 = pd.Timestamp(b['first_ts']); f1 = pd.Timestamp(b['last_ts'])
M['dateFirst'] = f'{f0.day} {f0.strftime("%B")}'; M['dateLast'] = f'{f1.day} {f1.strftime("%B")} {f1.year}'
lc = d.lesson_class.value_counts(normalize=True)
M['shareCatalogue'] = P(lc.get('public_catalogue', 0)); M['shareSample'] = P(lc.get('public_sample', 0))
M['shareCustomer'] = P(lc.get('customer_org', 0)); M['sharePersonal'] = P(lc.get('personal_generated', 0) + lc.get('user_generated', 0))
la = d.groupby('learner_id').account_class.first().value_counts(normalize=True)
M['shareGuest'] = P(la.get('guest_or_anonymous', 0)); M['sharePublic'] = P(la.get('public', 0))
M['shareOrg'] = P(la.get('organisation_account', 0)); M['shareEdu'] = P(la.get('education_account', 0), 1)
lk = sum(b[f'link_{f}_linked'] for f in ('finish', 'attempts', 'video', 'tutor', 'roleplay'))
le = sum(b[f'link_{f}_events'] for f in ('finish', 'attempts', 'video', 'tutor', 'roleplay'))
M['linkedEvents'] = I(lk); M['linkedPct'] = P(lk / le, 1)
nv = d.groupby('sitting').k.max()
M['medViews'] = I(nv.median()); M['singleViewPct'] = P((nv == 1).mean())
M['maxViews'] = I(nv.max())
M['baseHazard'] = P(d.end.mean(), 1)
hk = d.groupby(d.k.clip(upper=10)).end.mean()
M['hazOne'] = P(hk[1]); M['hazTwo'] = P(hk[2]); M['hazThree'] = P(hk[3]); M['hazTenPlus'] = P(hk[10])
M['nAttemptsPerSittingMulti'] = I((d.groupby('sitting').attempt.nunique() > 1).sum())
# content match
M['matchViewPct'] = P(b['match_rate_views_in_window']); M['matchEndPct'] = P(b['match_rate_by_end']['1'])
M['matchNonEndPct'] = P(b['match_rate_by_end']['0']); M['dwellRho'] = A2(b['dwell_agreement_spearman'])
M['submitMatchPct'] = P(b['submit_match_rate']); M['matchSittingPct'] = P(b['match_rate_sittings_any'])
pf = pd.Timestamp(b['prod_first_play']); M['prodFirstDate'] = f'{pf.day} {pf.strftime("%B")}'
M['authoredViewPct'] = P((d.authored == 1).sum() / (d.authored >= 0).sum())
M['nFeatDisplay'] = I(len(design(d, families=fams_for('display'))[0].columns))
M['nFeatExit'] = I(len(design(d, families=fams_for('exit'))[0].columns))
# RQ1
NM = {'M0': 'Pos', 'M1': 'Log', 'M2': 'PH', 'M3': 'GB', 'M4': 'RF', 'M5': 'GRU'}
for res, tag in ((ev, 'Disp'), (ex, 'Exit')):
    for m, n in NM.items():
        r = res['cv'][m]
        M[f'auc{tag}{n}'] = A(r['auc']); M[f'auc{tag}{n}lo'] = A(r['auc_lo']); M[f'auc{tag}{n}hi'] = A(r['auc_hi'])
        M[f'aucTemp{tag}{n}'] = A(res['temporal'][m]['auc']); M[f'aucTemp{tag}{n}lo'] = A(res['temporal'][m]['auc_lo']); M[f'aucTemp{tag}{n}hi'] = A(res['temporal'][m]['auc_hi'])
        M[f'aucUnseen{tag}{n}'] = A(res['temporal_unseen'][m]['auc'])
        M[f'brier{tag}{n}'] = A(r['brier']); M[f'ibs{tag}{n}'] = A(r['ibs'])
        M[f'calInt{tag}{n}'] = ('$-$' if r['cal_int'] <= -0.005 else '') + A2(abs(r['cal_int'])); M[f'calSlope{tag}{n}'] = A2(r['cal_slope'])
        M[f'aucHthree{tag}{n}'] = A(r['auc_h3']); M[f'aucHfive{tag}{n}'] = A(r['auc_h5'])
        M[f'aucEarly{tag}{n}'] = A(r['auc_early']); M[f'aucLate{tag}{n}'] = A(r['auc_late'])
        if m != 'M1':
            M[f'd{tag}{n}Log'] = D(r['d_M1']); M[f'd{tag}{n}Loglo'] = D(r['d_M1_lo']); M[f'd{tag}{n}Loghi'] = D(r['d_M1_hi'])
        for split, sp in (('cv', ''), ('temporal', 'Temp')):
            if m not in ('M3',) and 'd_M3' in res[split][m]:
                M[f'd{sp}{tag}{n}GB'] = D(res[split][m]['d_M3']); M[f'd{sp}{tag}{n}GBlo'] = D(res[split][m]['d_M3_lo']); M[f'd{sp}{tag}{n}GBhi'] = D(res[split][m]['d_M3_hi'])
        if m != 'M1':
            rt = res['temporal'][m]
            M[f'dTemp{tag}{n}Log'] = D(rt['d_M1']); M[f'dTemp{tag}{n}Loglo'] = D(rt['d_M1_lo']); M[f'dTemp{tag}{n}Loghi'] = D(rt['d_M1_hi'])
    fa = res['cv_fold_auc']['M3']; M[f'foldMin{tag}GB'] = A(min(fa)); M[f'foldMax{tag}GB'] = A(max(fa))
M['baseRate'] = A(ev['cv']['M0']['base'])
for m, n in NM.items():
    M[f'gainExit{n}'] = D(ex['cv'][m]['auc'] - ev['cv'][m]['auc'])
best_disp = max(['M3', 'M4'], key=lambda m: ev['cv'][m]['auc'])
M['cutDate'] = f"{pd.Timestamp(ts['cut']).day} {pd.Timestamp(ts['cut']).strftime('%B')}"
M['nTrainSit'] = I(ts['n_train_sittings']); M['nTestSit'] = I(ts['n_test_sittings']); M['nTestLearners'] = I(ts['n_test_learners'])
M['nTestUnseen'] = I(ts['n_test_learners_unseen']); M['nUnseenRows'] = I(ev['temporal_unseen_n_rows'])
# RQ2
def perm(dr, fam, sub):
    for r in dr['perm']:
        if r['family'] == fam and r['subset'] == sub: return r
FN = {'position': 'Pos', 'interaction_hist': 'Hist', 'content': 'Cont', 'context': 'Ctx', 'interaction_now': 'Now'}
for fam, n in FN.items():
    src = dx if fam == 'interaction_now' else dd
    for sub, s in (('all', 'All'), ('early', 'Early'), ('late', 'Late')):
        r = perm(src, fam, sub); M[f'perm{n}{s}'] = A(r['mean']); M[f'perm{n}{s}lo'] = ('$-$' if r['lo'] < 0 else '') + A(abs(r['lo'])); M[f'perm{n}{s}hi'] = A(r['hi'])
ab_ = dd['ablation']
for k, n in (('only_position', 'OnlyPos'), ('only_interaction_hist', 'OnlyHist'), ('only_content', 'OnlyCont'), ('only_context', 'OnlyCtx'),
             ('without_position', 'WithoutPos'), ('without_interaction_hist', 'WithoutHist'), ('without_content', 'WithoutCont'),
             ('without_context', 'WithoutCtx'), ('without_item_content', 'WithoutItem'), ('all', 'AllGB'),
             ('matched_only_all', 'MatchedAll'), ('matched_only_without_content', 'MatchedNoCont'), ('only_position_interaction', 'PosHist')):
    M['abl' + n] = A(ab_[k][0]); M['abl' + n + 'Early'] = A(ab_[k][1]); M['abl' + n + 'Late'] = A(ab_[k][2])
M['permPosAllExit'] = A(perm(dx, 'position', 'all')['mean']); M['permContAllExit'] = A(perm(dx, 'content', 'all')['mean'])
M['ablWithoutCtxDelta'] = D(ab_['without_context'][0] - ab_['all'][0])
M['ablWithoutItemDelta'] = D(ab_['without_item_content'][0] - ab_['all'][0])
M['ablMatchedContDelta'] = D(ab_['matched_only_all'][0] - ab_['matched_only_without_content'][0])
abx = dx['ablation']; M['ablOnlyNow'] = A(abx['only_interaction_now'][0]); M['ablOnlyNowEarly'] = A(abx['only_interaction_now'][1])
st = pd.DataFrame(dd['shap_top'])
def sd(f): r = st[st.feature == f]; return float(r.direction.iloc[0]) if len(r) else np.nan
# observed hazards for the directions described in the text
M['hazCiLow'] = P(d[d.ci <= 2].end.mean(), 1); M['hazCiHigh'] = P(d[d.ci >= 8].end.mean(), 1)
M['hazFirstTry'] = P(d[d.attempt_no == 1].end.mean(), 1); M['hazRepeatTry'] = P(d[d.attempt_no > 1].end.mean(), 1)
M['hazRevisit'] = P(d[d.revisit == 1].end.mean(), 1); M['hazNoRevisit'] = P(d[d.revisit == 0].end.mean(), 1)
M['hazPremade'] = P(d[d.lesson_type == 'premade'].end.mean(), 1); M['hazNotPremade'] = P(d[d.lesson_type != 'premade'].end.mean(), 1)
M['hazText'] = P(d[d.task_c == 'text'].end.mean(), 1); M['hazNotText'] = P(d[d.task_c != 'text'].end.mean(), 1)
hp = d[d.k > 1]
M['hazPrevSubmit'] = P(hp[hp.prev_n_finish > 0].end.mean(), 1); M['hazPrevNoSubmit'] = P(hp[hp.prev_n_finish == 0].end.mean(), 1)
M['hazPrevBusy'] = P(hp[np.expm1(hp.prev_log_busy) > 5].end.mean(), 1); M['hazPrevNoBusy'] = P(hp[np.expm1(hp.prev_log_busy) <= 5].end.mean(), 1)
M['hazGuest'] = P(d[d.account_class == 'guest_or_anonymous'].end.mean(), 1); M['hazOrgAcc'] = P(d[d.account_class == 'organisation_account'].end.mean(), 1)
M['hazPublicAcc'] = P(d[d.account_class == 'public'].end.mean(), 1)
mt = d[d.log_item_len >= 0]; q = mt.log_item_len.quantile([1/3, 2/3]).values
M['hazShortItem'] = P(mt[mt.log_item_len <= q[0]].end.mean(), 1); M['hazLongItem'] = P(mt[mt.log_item_len > q[1]].end.mean(), 1)
M['hazUnmatched'] = P(d[d.log_item_len < 0].end.mean(), 1); M['hazMatched'] = P(mt.end.mean(), 1)
M['premadeViewPct'] = P((d.lesson_type == 'premade').mean())
# RQ3
ec = r3['etype_counts']; sh = r3['etype_share_uncensored']
M['nPaused'] = I(ec['paused']); M['nAbandoned'] = I(ec['abandoned']); M['nCompleted'] = I(ec['completed']); M['nCensored'] = I(ec['censored'])
M['pctPaused'] = P(sh['paused']); M['pctAbandoned'] = P(sh['abandoned']); M['pctCompleted'] = P(sh['completed'])
M['nUncensored'] = I(ec['paused'] + ec['abandoned'] + ec['completed'])
M['pctNonCompReturn'] = P(r3['noncompleted_ends_that_return'])
rh = r3['return_h']; M['retMedianH'] = F(rh['median'], 1); M['retQlowH'] = F(rh['q25'], 1); M['retQhighH'] = F(rh['q75'], 0)
M['retDay'] = P(rh['within_24h']); M['retTwoH'] = P(rh['within_2h']); M['retWeek'] = P(rh['over_7d'])
M['retNewAttempt'] = P(1 - r3['paused_return_same_attempt'])
M['pausedThenCompleted'] = P(r3['paused_then_completed'])
M['learnersOnlyAbandon'] = P(r3['learners_only_abandon']); M['nLearnersUncens'] = I(r3['learners_uncensored'])
M['nPairs'] = I(r3['learner_lesson_pairs']); M['pairsCompleted'] = P(r3['learner_lesson_completed_share'])
M['valN'] = I(r3['prod_attempt_match_n']); M['valMatchPct'] = P(r3['prod_attempt_match_rate']); M['valAgree'] = P(r3['validation_agreement'])
M['valRecall'] = P(r3['validation_recall_prod_completed']); M['valPrecision'] = P(r3['validation_precision'])
M['valAttemptsWindow'] = I(r3['prod_attempts_in_window']); M['valOpen'] = I(r3['prod_open_attempts'])
M['nExclNotInProd'] = I(ex_['attempt_not_in_prod']); M['nExclNotInProdSess'] = I(ex_['attempt_not_in_prod_sessions']); M['joinPct'] = P(b['sessions_joining_prod'], 1)
for res, tag in ((ab, 'Ab'), (pa, 'Pa')):
    for m, n in NM.items():
        if m in res['cv']:
            M[f'auc{tag}{n}'] = A(res['cv'][m]['auc']); M[f'auc{tag}{n}lo'] = A(res['cv'][m]['auc_lo']); M[f'auc{tag}{n}hi'] = A(res['cv'][m]['auc_hi'])
            M[f'aucEarly{tag}{n}'] = A(res['cv'][m]['auc_early'])
    M[f'base{tag}'] = P(res['cv']['M0']['base'], 1)
rv = r3['ret_vs_abandon']
M['rvN'] = I(rv['n']); M['rvNret'] = I(rv['n_return']); M['rvLearners'] = I(rv['n_learners'])
M['rvGB'] = A(rv['auc_gb']); M['rvGBlo'] = A(rv['auc_gb_ci'][0]); M['rvGBhi'] = A(rv['auc_gb_ci'][1])
M['rvLR'] = A(rv['auc_lr']); M['rvLRlo'] = A(rv['auc_lr_ci'][0]); M['rvLRhi'] = A(rv['auc_lr_ci'][1])
M['rvPos'] = A(rv['auc_pos']); M['rvPoslo'] = A(rv['auc_pos_ci'][0]); M['rvPoshi'] = A(rv['auc_pos_ci'][1])
C = r3['contrast']
for lab, t in (('abandoned', 'Ab'), ('paused', 'Pa')):
    c = C[lab]
    M[f'medViews{t}'] = I(c['median_views']); M[f'single{t}'] = P(c['single_view']); M[f'medEng{t}'] = F(c['median_engaged_min'], 1)
    M[f'anyWrong{t}'] = P(c['any_wrong']); M[f'guest{t}'] = P(c['guest']); M[f'sample{t}'] = P(c['public_sample']); M[f'org{t}'] = P(c['org'])
    M[f'firstTry{t}'] = P(c['first_attempt']); M[f'prior{t}'] = P(c['prior_sitting'])
for k in ('views', 'engaged', 'guest', 'public_sample', 'single', 'prior'):
    M['p' + k.replace('_', '').capitalize()] = PV(r3['test_' + k])
M['singleCompleted'] = P(r3['single_view_share_by_type']['completed'])
M['medViewsCompleted'] = I(r3['median_views_by_type']['completed'])
sc = r3['sens_censored_as_abandoned_share']; M['sensAbandonPct'] = P(sc['abandoned']); M['sensPausedPct'] = P(sc['paused'])
f7 = se['_f7_etype']; M['fSevenAbandoned'] = I(f7['abandoned']); M['fSevenCensored'] = I(f7['censored'])
M['fSevenAbandonPct'] = P(f7['abandoned'] / (f7['abandoned'] + f7['paused'] + f7['completed']))
for t, n in (('_g10', 'Ten'), ('_g60', 'Sixty')):
    M[f'nSit{n}'] = I(se[t]['n_sittings']); M[f'aucGap{n}GB'] = A(se[t]['M3']); M[f'aucGap{n}RF'] = A(se[t]['M4'])
    M[f'aucGap{n}Log'] = A(se[t]['M1']); M[f'aucGap{n}Pos'] = A(se[t]['M0'])
# item-text features (35_text.py)
M['textMatchPct'] = P(b['text_match_rate_views_in_window']); M['textNonEmptyPct'] = P(b['text_nonempty_rate_matched'])
M['nRoundsText'] = I(tx['n_rounds_with_text']); M['nSvd'] = I(tx['svd_components'])
for k, n in (('base', 'Base'), ('text', 'Text'), ('svd', 'Svd'), ('svd_shuffled', 'Shuf'), ('matched_base', 'MBase'), ('matched_text', 'MText')):
    M['aucTx' + n] = A(tx['auc'][k]['auc']); M['aucTx' + n + 'Early'] = A(tx['auc'][k]['auc_early']); M['aucTx' + n + 'Late'] = A(tx['auc'][k]['auc_late'])
for k, n in (('text_vs_base', 'TextBase'), ('svd_vs_base', 'SvdBase'), ('svd_vs_text', 'SvdText'), ('shuffled_vs_base', 'ShufBase'),
             ('svd_vs_shuffled', 'SvdShuf'), ('matched_text_vs_base', 'MTextBase')):
    M['dTx' + n] = D(tx['diff'][k]['d']); M['dTx' + n + 'lo'] = D(tx['diff'][k]['lo']); M['dTx' + n + 'hi'] = D(tx['diff'][k]['hi'])
def tperm(fam, sub):
    for r in tx['perm']:
        if r['family'] == fam and r['subset'] == sub: return r
for fam, n in (('content_text', 'Txt'), ('content', 'ContInTx'), ('content_all', 'ContAllTx')):
    for sub, s_ in (('all', 'All'), ('early', 'Early'), ('late', 'Late')):
        r = tperm(fam, sub); M[f'perm{n}{s_}'] = ('$-$' if r['mean'] < 0 else '') + A(abs(r['mean']))
for k, n in (('words', 'Words'), ('lix', 'Lix')):
    M[f'haz{n}Low'] = P(tx[f'hazard_by_{k}']['low'], 1); M[f'haz{n}High'] = P(tx[f'hazard_by_{k}']['high'], 1)
M['textWordsCutLow'] = I(np.expm1(tx['hazard_by_words']['cut_low'])); M['textWordsCutHigh'] = I(np.expm1(tx['hazard_by_words']['cut_high']))
# decision view of the abandonment hazard (45_decision.py)
M['decPrev'] = P(dc['prevalence'], 1); M['decNViews'] = I(dc['n_views']); M['decNAbandon'] = I(dc['n_abandon_views'])
M['decPositiveUntil'] = A2(dc['rf_positive_until'])
for k, n in (('rf_5', 'RfFive'), ('rf_10', 'RfTen'), ('rf_20', 'RfTwenty'), ('pos_10', 'PosTen'), ('pos_20', 'PosTwenty')):
    o = dc['operating'][k]
    M['dec' + n + 'Recall'] = P(o['recall']); M['dec' + n + 'Prec'] = P(o['precision']); M['dec' + n + 'Lift'] = F(o['lift'], 1)
    M['dec' + n + 'Cont'] = P(o['flagged_composition'].get('continue', 0)); M['dec' + n + 'Paused'] = P(o['flagged_composition'].get('paused', 0))
    M['dec' + n + 'First'] = P(o['first_view_share'])
# reviewer checks (47_review_checks.py)
M['retOverFortnight'] = P(rc['paused_return_over_14d_share'], 1); M['retOverFortnightFu'] = P(rc['paused_with_14d_followup_return_over_14d_share'], 1)
fw = rc['fixed_window_share']; M['fixPaused'] = P(fw['paused']); M['fixAbandoned'] = P(fw['abandoned']); M['fixCompleted'] = P(fw['completed'])
M['fixNonCompReturn'] = P(rc['fixed_window_noncompleted_return'])
M['abThenOtherLesson'] = P(rc['abandoned_then_other_lesson_share'])
M['matchWinEnd'] = P(rc['match_in_window_by_end']['1']); M['matchWinNonEnd'] = P(rc['match_in_window_by_end']['0'])
M['matchWinOther'] = P(rc['match_in_window_by_task']['other']); M['matchWinFirst'] = P(rc['match_in_window_first_view']); M['matchWinLater'] = P(rc['match_in_window_later_view'])
M['hazWinMatched'] = P(rc['hazard_in_window_matched'], 1); M['hazWinUnmatched'] = P(rc['hazard_in_window_unmatched'], 1)
def SG(x, n=1): return ('$-$' if x < 0 else '+') + f'{abs(x):.{n}f}'
cc = rc['contrast_ci']
for k, n, sc, nd in (('views_median', 'Views', 1, 1), ('engaged_median', 'Engaged', 1, 1), ('single_share', 'Single', 100, 0),
                     ('guest_share', 'Guest', 100, 0), ('sample_share', 'Sample', 100, 0), ('prior_share', 'Prior', 100, 0)):
    M[f'ctr{n}D'] = SG(cc[k]['d'] * sc, nd); M[f'ctr{n}Lo'] = SG(cc[k]['lo'] * sc, nd); M[f'ctr{n}Hi'] = SG(cc[k]['hi'] * sc, nd)
M['abFirstView'] = P(rc['abandon_events_first_view_share']); M['abGuest'] = P(rc['abandon_events_guest_share']); M['abSample'] = P(rc['abandon_events_sample_share'])
# figure ranges
M['figRetMaxH'] = I(fr['return_h_max']); M['figRelMax'] = A2(fr['reliability_max'])
M['hpTrees'] = '300'; M['hpLeaves'] = '15'; M['hpLR'] = '.05'; M['hpMinLeaf'] = '20'; M['gruUnits'] = '32'; M['temporalQ'] = '70\\%'
M['ciLevel'] = '95\\%'; M['hThree'] = '3'; M['hFive'] = '5'
M['nBoot'] = I(int(os.environ.get('NBOOT', 1000))); M['nFolds'] = '5'; M['gapMin'] = '30'; M['followDays'] = '14'
M['seedFold'] = I(SEED).replace('{,}', '')
for k in M: assert not any(ch.isdigit() for ch in k), k
with open(OUTF, 'w') as f:
    f.write('% generated by analysis/scripts/60_macros.py; do not edit\n')
    for k, v in sorted(M.items()): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
if 'MACRO_OUT' not in os.environ:
    json.dump({'macros': M, 'build': b, 'rq1_display': ev, 'rq1_exit': ex, 'abandon': ab, 'pause': pa,
               'rq2_display': dd, 'rq2_exit': dx, 'rq3': r3, 'sensitivity': se, 'temporal_split': ts},
              open(os.path.join(OUTD, 'stats.json'), 'w'), indent=1, default=str)
print(len(M), 'macros')
