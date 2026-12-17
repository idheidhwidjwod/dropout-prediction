# N3 notes: analysis log, deviations, judgement calls, claims check

## Analysis log (15 Oct 2026)
1. Read BRIEF, DATA.md, CLEANING.md (sections 7-8), SPEC, L2 README. L2 already reports a descriptive session-end
   hazard and weak clusters on aggregates; N3 reuses none of its tables and does not cite it.
2. Profiled `clean/posthog/events`: 35,031 chunk exits, 25,930 with a session id (2,008 attempts, 711 learners);
   attempts can span weeks; `ci` resets per subsection; 75 attempts carry more than one learner hash.
3. Feasibility of the production join: no shared ids (0 of 2,008 attempt hashes in `prod/lesson_attempts`). A
   lesson + submission-time match (5 s) matched 58% of views and reproduced dwell (Spearman .98).
4. Wrote `analysis/plan.md` before fitting any model.
5. First model run (exit-time features, attempt-level sittings, submission-time match, `source` feature):
   gradient-boosted AUC .80. SHAP showed `source_unknown` as the top feature -> found that `person_lesson.source` is filled
   by completion events (future information). Also found that the submission-time match status differs by outcome
   (no submission at the last view). Both are leakage; see deviations D1-D3.
6. Rebuilt with display-time features (earlier views only), a delivery-time match and no `source`. Display AUC fell to
   about .74-.75; exit-time to about .77.
7. Found that 38 "returns" occurred within 30 min in a new attempt (restarts). Redefined sittings at learner x lesson
   level (D4). Final run: everything in `analysis/run.sh`, log in `analysis/output/run_full.log`.

8. Coordinator update (CLEANING.md section 9): telemetry `attempt` now equals production `attempt`. Replaced the
   time-based content match by the exact join (attempt -> curriculum -> generations -> rounds with order == ci, latest
   round delivered before the view's exit -> activities) and the completion validation by a direct join on attempt
   (closed attempts only; open attempts have no ended_reason). Dropped 38 attempts (1,234 rows) absent from the production
   export. Reran run.sh end to end; claims check regenerated; two wordings changed (GRU vs GB, PH vs logistic), plus the
   return-vs-abandonment adjective and the current-view claim (now stated within the exit-time model).

## Deviations from the plan / SPEC
- D1 Prediction moment: the plan had one moment (exit). Added the display moment as primary; exit kept as upper bound.
  History features are lagged (views 1..k-1); `interaction_now` family only in exit mode.
- D2 Production match (superseded by the exact join in step 8; kept for the record): plan said nearest submission time within 5 s; replaced by delivery time (round created within
  60 s after the previous exit and before the view's exit; first view: within 5 s of exit minus wall time), because match
  status by submission leaks the outcome. Match rate 78% of views from 27 Aug (prod rounds start); 58% at sitting ends vs
  76% elsewhere, hence the matched-only sensitivity.
- D3 Dropped `source` (leak). Dropped `matched` flag as an explicit feature (missingness still visible via `pmod_c =
  unmatched` and -1 codes; matched-only sensitivity covers it).
- D4 Sitting = learner x lesson run with gaps <= 30 min (plan: within attempt).
- D5 "Random survival forest / Cox" (SPEC) implemented as random-forest discrete hazard and Prentice-Gloeckler
  grouped-time PH on the same person-period table (comparable rows and metrics; sksurv not installed and RSF needs static
  covariates). Recorded as a story change.
- D6 IBS uses the hazard at view k held constant for h = 1..10 (stated in Method); it is a comparison metric, not a
  survival-curve estimate with future covariates.
- D7 Permutation "intervals" in Figure 4 are the range of fold means (stated in caption), not bootstrap CIs.

## Judgement calls
- Exclusions: research_participant accounts (BRIEF) and research_study lessons (run under study instructions); rows
  without lesson label (402) because return detection needs the lesson; learner_known = False (69).
- Modal learner for multi-learner attempts (identity merges).
- Event linking: each non-view event goes to the next view exit of the same attempt (96.6% linked; the rest happened
  after the last logged exit).
- Completion window: completion event between sitting start - 1 min and last view + 30 min. Validation vs production
  `ended_reason` by exact attempt join on 1,023 closed attempts (687 still open): agreement 95%, recall 97%, precision 90%.
- Exact content join: when several rounds share curriculum and position (other subsections, regenerations), the one
  delivered most recently before the view's exit is taken; median lag from round creation to view exit 40 s.
- Abandoned needs >= 14 days of follow-up; 7-day sensitivity and censored-as-abandoned sensitivity reported.
- Hyper-parameters fixed a priori (HistGB 300 trees / 15 leaves / lr .05 / min leaf 40 / l2 1; RF 300 trees / min leaf
  20; logistic C .5; cloglog ridge 1e-3; GRU 32 units, Adam 1e-3, wd 1e-4, patience 6). Three seeds for stochastic models.
- OMP_NUM_THREADS=1 with joblib over folds (HistGB was 10x slower with many threads on this machine).
- Palette: BRIEF colours; the validator flags indigo vs dark indigo (RF vs GB) and amber vs dark amber as close for
  normal vision, so model identity is carried by row labels and marker shapes, not colour alone.
- Alt text (`\Description`) contains approximate values read off the rendered figures; these are the only digits not
  produced by macros, and `check_macros.py` exempts `\Description` blocks explicitly.
- No LLM was used in the pipeline (no labelling task); no API spend.

## Anonymity grep
Pattern (case-insensitive) over `paper/sections`, `paper/main.tex`, `paper/macros.tex`, `paper/references.bib`, the
PDF text and the figure PDFs: a list of organisation, customer, lesson-code, place and person names (kept in the
working repository, left out of this public copy). Hits: only false positives ("role play", "whole", "L@S"). No lesson codes, org tokens, names or places
are printed; customer lessons appear only as a share ("customer lessons").

## CLAIMS CHECK (generated from paper/macros.tex after the final run, exact-join version)

| claim | macro(s) | ok? |
|---|---|---|
| Tree ensembles best when the view is shown | `aucDispRF, aucDispGB vs others` | ok |
| RF and GB do not differ reliably | `dDispRFGB CI spans 0` | ok |
| GB better than logistic | `dDispGBLoglo>0` | ok |
| Grouped PH slightly worse than logistic | `dDispPHLoghi<0` | ok |
| GRU no better than GB (CV) | `dDispGRUGB CI spans 0, point <0` | ok |
| GRU worse than GB on temporal split | `dTempDispGRUGBhi<0` | ok |
| Ranking holds on temporal split | `aucTempDisp RF,GB > GRU > Log > Pos` | ok |
| Linear models over-confident | `calSlopeDispLog, calSlopeDispPH < .7` | ok |
| Trees/GRU calibration acceptable | `calSlopeDispGB/RF/GRU in .8-1.3` | ok |
| Every learned model gains at exit | `gainExit*>0` | ok |
| Current view alone well above position | `ablOnlyNow > aucDispPos` | ok |
| Position strongest family when shown | `permPosAll` | ok |
| Context adds no measurable discrimination | `permCtxAll, ablWithoutCtxDelta` | ok |
| Earlier views matter more early | `permHistEarly>permHistLate` | ok |
| Content more late; strongest family from view 4 | `permContLate>permContEarly and >permPosLate` | ok |
| Current view outweighs other families within the exit-time model | `permNowAll > permPosAllExit, permContAllExit` | ok |
| Deep positions end more | `hazCiHigh>hazCiLow` | ok |
| Revisits end more | `hazRevisit>hazNoRevisit` | ok |
| Repeat tries end more | `hazRepeatTry>hazFirstTry` | ok |
| After submission lower hazard | `hazPrevSubmit<hazPrevNoSubmit` | ok |
| Text views end more | `hazText>hazNotText` | ok |
| Short items end more | `hazShortItem>hazLongItem` | ok |
| Long generation wait lower hazard | `hazPrevBusy<hazPrevNoBusy` | ok |
| Most non-completed ends return | `pctNonCompReturn>50` | ok |
| More than a third of pauses later completed | `pausedThenCompleted>33` | ok |
| Most returns open a new attempt | `retNewAttempt>50` | ok |
| Abandoned sittings shorter/lighter | `medViewsAb<Pa, medEngAb<Pa` | ok |
| No evidence of difference in earlier sitting | `pPrior` | ok |
| Abandonment more predictable than pausing | `aucAbRF>aucPaRF` | ok |
| Return vs abandonment modest | `rvGB .65-.76` | ok |
| Gap sensitivity preserves ranking | `aucGap* RF,GB > Pos` | ok |
| Completion label validated | `valAgree>90` | ok |

All numbers are macros; `check_macros.py` reports OK.

## Continuation (26 Oct 2026)
Scope: Phase A (continue the work on existing data), then an AIED-style reviewer pass and a revision (see
`review/aied-review-2026-10-26.md` and `review/response-2026-10-26.md`).

1. Re-read BRIEF, SPEC, plan, NOTES, README, all sections, scripts, DATA.md and CLEANING.md sections 7-9. Confirmed that
   `clean/prod/activities.jsonl` was re-cleaned after the 15 Oct run (file time 11:40 vs build 02:44): rebuilt the
   person-period table under `TAG=_txt` and compared it with the cached `pp.csv.gz`: identical on all 93 shared columns
   (row order, labels, every feature), same build counts. The rebuilt table (with six new columns) replaced
   `pp.csv.gz`; cached predictions `pred_*.csv.gz` therefore remain valid and were reused. Nothing else was refitted.
2. Config (Phase A item 2): no absolute path with the company folder existed in the scripts (all paths were relative to
   the paper folder); `common.py` now defines `CLEAN` from `N3_DATA_DIR` (default `../../../data/clean`), used by
   `00_build.py`, `40_rq3.py` and the new `35_text.py`. `run.sh` header updated.
3. Item-text features (Phase A item 1). `scripts/textfeat.py` extracts the learner-visible text of a production item
   (statement, pre/post text, question, scenario, instruction, option and item labels, mermaid node labels; a HIDDEN key
   list excludes answer keys, rationales, expected answers, evaluation criteria, URLs, ids). Features per round, joined
   through the existing exact round match in `00_build.py`: words, sentences, LIX readability (words/sentence + % words
   over six letters; language-independent, lessons are en/fr/de), number of interactive elements (options, items,
   nodes, blanks, subtasks, zones), instruction words. `-1` when unmatched. The round id is stored in `pp.csv.gz` so
   that texts are read from the production file at analysis time; no item text is copied into the paper folder.
   Match: text available for 92.2% of views in the production window (= the content match), non-empty for 98.6% of
   matched views (empty: on-demand Q&A chunks and some mini role plays).
   `35_text.py` (display mode, same folds, seeds 1-3 averaged as in 10_models.py; base reproduces the cached M3 to 1e-16):
   base .754; + text scalars .753 (diff -.002, CI -.007 to +.003); + 16-dim SVD of char-n-gram TF-IDF fitted inside the
   training fold .754 (-.001, CI -.007 to +.005); shuffled-embedding control .751 (SVD vs control +.003, CI -.004 to
   +.010); matched views only: -.000 (CI -.006 to +.005). Permutation loss of the text family .009 (early .006, late
   .010) vs .041 for the rest of the content family in that model. Descriptive: long items (> 47 words) end 5.5% vs
   9.5% for the shortest tercile; hardest LIX tercile 10.3% vs 7.0%. Verdict reported in the paper: no evidence that
   wording adds beyond length and modality. Runtime about 3 minutes.
4. Decision view (Phase A item 3). `45_decision.py` uses the cached abandonment predictions: decision-curve net benefit
   by threshold (Vickers and Elkin 2006) and operating points at top 5/10/20% of views. RF at 10%: recall 43%, precision
   12.5%, lift 4.3; 77% of flagged views continue, 9% end in a pause; positive net benefit up to threshold .27, above
   flag-all everywhere. New Figure 6 (`decision.pdf`) and a "What a flag would do" paragraph in RQ3; discussion and
   conclusion updated. `55_figures.py` and `60_macros.py` extended (macros `tx*`, `dec*`, `haz{Words,Lix}*`).
5. Macro formatting: differences with |d| < .0005 now print as `.000` (was `$-$.000`); only `gainExitPos` (unused) and
   `dTxMTextBase` are affected.
6. References added for the background and review (all verified via Crossref, logged in `paper/refs-verified.md`):
   beck2013, kizilcec2015, botelho2019, prenkaj2020, cocea2009, baker2010, vickers2006, arnold2012, jayaprakash2014,
   sharkey2014, whitehill2015 (SSRN DOI of the EDM 2015 paper), mills2014, moore2026.
7. Reviewer pass (Phase B): `review/aied-review-2026-10-26.md` written against the PDF built after steps 1-6 (score 3,
   confidence 4). Revision per `review/response-2026-10-26.md`. New script `47_review_checks.py` (cached tables only):
   returns after 14 days 3.2% of pauses (4.4% among pauses with >= 14 d follow-up); fixed 14-day window: paused 38.7%,
   abandoned 35.3%, completed 25.9%, 52% of non-completed ends return; 38.6% of abandoned ends are followed by the
   learner's activity on another lesson; in the production window end views matched 85.9% vs 92.9%, unmatched views are
   mostly "other"-modality screens (45.8% matched) and first views (85.2% vs 92.9%), hazard 16.3% vs 8.4%;
   learner-clustered bootstrap intervals for the five RQ3 contrasts exclude zero, the earlier-sitting one spans it;
   abandonment events are 33% first views, 28% guests, 32% try-out samples. Macros `retOverFortnight*`, `fix*`,
   `abThenOtherLesson`, `matchWin*`, `hazWin*`, `ctr*`, `ab{FirstView,Guest,Sample}`.
8. Not done, and why: an interaction-aware linear baseline (outside the pre-registered model set; would need a full CV
   refit; left as future work); tab-hidden row events (re-export not available).
9. Text changes: abstract rewritten to lead with the label finding (150 words); key insights reordered; "no evidence"
   wording for the GRU, context and wording; calibration slopes described rather than graded; main-effects caveat at
   the RQ1 comparison; match mechanism in RQ2; fixed window, other-lesson share, clustered intervals and first-view
   shares in RQ3; reproducibility statement and newcomer/withholding misuse in Ethics; conclusion qualified;
   Figure 5 placed `[b]` so it follows Figures 3 and 4; "to our knowledge" claim scoped.
10. Anonymity grep (same pattern as the 15 Oct run) over sections, main.tex, macros.tex, references.bib, the PDF text
    and the figure PDFs: only false positives ("whole", "role play", "L@S", the words "baseline" and macro names containing "Basel"
    (`...Baselo`, `...BaseLate`), the author surname "Stiehler" (contains "ehl") and the first name of a cited author
    of the Prenkaj et al. 2020 survey). No platform, affiliation, customer, place or lesson-code token is printed.
11. Spend: zero (no LLM calls; no new packages).

## CLAIMS CHECK additions (26 Oct 2026)

| claim | macro(s) | ok? |
|---|---|---|
| Item wording adds nothing beyond length/modality | `dTxTextBase CI spans 0; dTxSvdShuf CI spans 0; dTxMTextBase CI spans 0` | ok |
| Text family small vs rest of content | `permTxtAll < permContInTxAll` | ok |
| Long items end less, hard text ends more (descriptive) | `hazWordsHigh < hazWordsLow; hazLixHigh > hazLixLow` | ok |
| Top-10% flag: 43% recall, 12% precision, lift 4.3 | `decRfTenRecall, decRfTenPrec, decRfTenLift` | ok |
| RF net benefit > flag-all everywhere, > 0 up to .27 | `decPositiveUntil; curves in decision.json` | ok |
| "Right about once in eight" | `decRfTenPrec = 12%` | ok |
| Fixed window keeps majority returning | `fixNonCompReturn > 50` | ok |
| Only 3.2% of returns after 14 d | `retOverFortnight` | ok |
| 39% of abandoned ends followed by other-lesson activity | `abThenOtherLesson` | ok |
| End views matched less in window; unmatched = other/first views | `matchWinEnd < matchWinNonEnd; matchWinOther; matchWinFirst < matchWinLater` | ok |
| Clustered intervals exclude zero except prior sitting | `ctr*Lo/Hi` | ok |
| Abandonment events not only newcomers | `abFirstView, abGuest, abSample < 50` | ok |
| RF calibration slope above one | `calSlopeDispRF = 1.27` | ok |

## Abstract trim (26 Oct 2026, coordinator)
One phrase shortened to bring the abstract to 150 words; PDF rebuilt; check_macros OK.

## Reproduction on the research share (4 Nov 2026, course team)
Full pipeline rerun (`run.sh --no-pdf`, NBOOT=1000) on Windows 11, Python 3.14.7, pinned requirements; `check_macros.py` OK.
- D8 Data source: Ariadne research share level B (`levelB_2026-10-15`, MANIFEST checksums verified) instead of the internal
  clean layer. The share removes customer lessons and leftover internal accounts: 33,618 raw view exits (was 35,031);
  analysed sample 17,436 views, 1,580 sittings, 1,604 attempts, 535 learners, 146 lessons (was 18,755 / 1,677 / 1,710 /
  543 / 160); ends 546 paused / 477 abandoned / 353 completed / 204 censored. Exclusion counts that do not depend on
  customer lessons are identical (69 / 3,446 / 2,024); content match in window 92.2% (unchanged).
- Windows run notes (no code change): pass a relative interpreter (`PY=.venv/Scripts/python.exe`, run.sh does not quote
  `$PY` and the checkout path contains a space); set `PYTHONUTF8=1` (open() without encoding defaults to cp1252);
  leave `NBOOT` unset rather than empty (`int('')` fails in 20_eval.py; .env.example has the empty line).
- Results: display CV AUC within .002 of the reference for all six models (M0 .645, M1 .708, M2 .698, M3 .754, M4 .761,
  M5 .741); calibration slopes unchanged except M2 (.60 -> .69). RQ2 family order unchanged (position .105, content .069,
  earlier views .047, context .005). RQ3: abandonment RF .799, pausing RF .672, return vs abandonment GB .708
  (CI .641-.765). Item-text ablation still null (+text .003, CI -.001 to +.008; SVD vs shuffled +.004, CI -.003 to +.011).
- Claim that changes: "GRU worse than GB on the temporal split" no longer holds (dTempDispGRUGB -.017, CI -.039 to
  +.004; M5 temporal .742 vs .731); GRU results vary with torch threading/seed, as the README warns. Every other claim of
  the claims check keeps its direction. 589 of 741 macros changed value (smaller sample), none changed sign except the
  near-zero ones (ablWithoutCtxDelta +.003, dTxTextBase +.003).

## Work package 3: psychology of leaving, as a choice (18 Nov 2026, course team)
Scripts: `momentum.py` (features), `36_momentum.py` (E4), `37_choice.py` (E5); added to `run.sh` after 35_text.py.
Outputs: `output/momentum_e4.json`, `output/choice_e5.json` (aggregates only). Plan sections E4 and E5 were written
(and the E4 implementation decisions added) before these scripts were run.
- Checks: base M3 reproduced exactly (max abs diff 1e-16 vs cached predictions); static momentum features unchanged
  when 300 random sittings are truncated after a random view (no use of later views); fold-fit references (expected
  dwell per modality x length cell, population sitting norms) are learned on training rows only. Top-10 SHAP features
  of the M3 + momentum model contain no bookkeeping field.
- Finding (not changed): `lesson_n_subsections` counts distinct subsection labels, which are unique per generation, so
  it measures how many generations a lesson had (popularity, partly from later sittings), not its length.
- Implementation details not spelled out in the plan: in E5, progress and recent accuracy enter as value (0 when
  undefined) plus a "known" indicator instead of -1 codes; fatigue ratio clipped at 20, rapid count and modality run
  at 10, k and ci at 30. Modality reference category = logged "other"/role play.
- D9 (E5 model form): the nested logit's lambda went to its lower bound (torch 0.001; Biogeme stopped at 0.19 without
  converging, log-likelihood 2.2 below torch): the likelihood is nearly flat in lambda, so lambda is not identified with
  alternative-specific attributes. Both fits beat the multinomial logit (LL -5184 / -5186 vs -5192; LR p < .001 on the
  torch fit). At lambda -> 0 the nested logit becomes a sequential logit (level 1: continue / stop / complete; level 2:
  abandonment vs pause among stops), so coefficients, out-of-fold probabilities and the 200 bootstrap refits use that
  explicit sequential form. Decided after seeing lambda; the predictive comparison was not run before the switch.
- Interpretation note: the hazard target `end` includes completions, so a higher hazard near the end of the lesson
  ("progress", SHAP direction opposite to the goal-gradient expectation) is partly mechanical; the sequential logit
  separates completion and shows no evidence of a progress effect on stopping.
- Trade-offs against k (pre-registered as beta_x / beta_k) are awkward because the per-view effect of k is negative
  once the first view is separated; odds ratios exp(beta) are reported alongside.
- Report material: `56_wp3_report.py` writes `paper/figures/wp3_mechanisms.pdf`, `paper/figures/wp3_choice_effects.pdf` and `output/wp3_summary.md` (every package-3 number, generated from the JSON outputs).
- Robustness checks (exploratory, `38_momentum_checks.py`, output `momentum_checks.json`; not in the plan): the E4 gain
  holds on matched views only (88% of views, refitted on that subset), so it is not an artefact of the production join;
  it also holds for the horizon AUCs (end within 3 and 5 views); calibration slope is unchanged and Brier / integrated
  Brier improve slightly. Exact values in `wp3_summary.md`.
- Unit tests: `analysis/tests/test_momentum.py` (8 tests on a synthetic table, no project data), run with
  `analysis/.venv/Scripts/python -m pytest analysis/tests -q`; needs `pytest`, installed in the venv but not pinned in
  requirements.txt (test-only dependency).

### E6 Nested-CV tuning of M3 (18 Nov 2026, exploratory; plan.md E6 written before fitting)
- Script `analysis/scripts/39_tuning.py` -> `output/tuning_e6.json` (runtime about 10 min on 7 cores, no GPU, no cost).
- Two settings won the inner search (each in 2-3 of 5 outer folds); both are more regularised than the draft setting
  (features per split .5, l2 3-10, learning rate .02-.03). Numbers are reported from the JSON via 56_wp3_report.py.
- Inner AUC is below outer AUC (inner models train on 2/3 of the outer training set), so no sign of search optimism.
- Not adopted as the default M3 of the paper: exploratory, and the temporal split shows no evidence of a gain.

### Code review of the WP3 scripts and fixes (24 Nov 2026)
An ML review of momentum.py and 36-39 (static, no data opened) found no leakage of future labels, and these issues:
- **Fixed (D10), changes E4/E5/E6 numbers**: a view whose dwell was not logged had log_dwell = 0 and was treated as a
  0-second ("rapid") view in prev_dwell_resid, prev_rapid, rapid_count and dwell_slope. Its residual is now missing
  (no rapid flag) and the slope uses observed dwells only. Unit test added.
- **Fixed**: "earlier sittings" for the fatigue norms now require the earlier sitting to have stopped more than one
  sitting gap (30 min) before the current start (otherwise it could still have continued). Unit test added.
- **Fixed**: item-length terciles of the effort cells are learned on training rows only.
- **Fixed**: the bootstrap of 39_tuning.py uses its own random stream (independent of the setting draws).
- **Documented, E6**: HistGradientBoosting with max_features = 1 is deterministic, so the draft setting's 3-seed
  average is three identical models, while the tuned settings (max_features .5) are genuine 3-model ensembles. Part of
  the tuning gain is therefore ensembling; 41_explore.py reports the tuned setting with one seed (c02s) to size it.
- **Documented, E5**: the cached end-of-sitting predictions (M1, M4) come from folds computed on the full table, the
  sequential logit from folds computed after removing censored sittings; the price-of-interpretability comparison for
  the end target is therefore on slightly different fold partitions (abandon and pause share the filtered folds).
- **Documented, E4**: effort_x_fatigue is counted under "effort" but carries fatigue information, and permutation
  importance per mechanism is conditional on correlated base columns (k, elapsed time); fatigue is likely understated.
- All WP3 scripts were rerun after the fixes (24 Nov); the numbers in wp3_summary.md supersede the 18 Nov ones.

### E7-E12 second round (24 Nov 2026; plan.md E7-E12 written before computing)
Numbers are in output/wp3_summary.md (generated by 56_wp3_report.py from the JSON files); only readings here.
- **E12 search**: 19 candidates on development learners (80%), round 2 (4 candidates) added after seeing round 1;
  development AUCs plateau around .76 (lesson drop-off rates, time since the last sitting and blends did not help).
  The pre-set rule chose c05 (display set + momentum + item-text scalars, tuned gradient boosting). The lockbox was
  evaluated once (42_lockbox.py). The lockbox AUC is higher than the development AUC for all three models, including
  the paper model, so part of the level is the lockbox learners being easier; the paired differences are the
  meaningful part. Lockbox learners were in the CV that shaped E4/E6 (caveat stated in plan.md).
- **Reading of the .80 target**: not reached for the end of a sitting (lockbox 95% CI includes .80); the abandonment
  hazard (E9, CV) is above .80 for the improved model, but it was already near .80 in the paper (M4).
- **E7**: the temporal test part has about a third as many ends as training and covers one month, so the confidence
  interval is wide; its point estimate is in line with the CV gain. The periods differ strongly (adversarial AUC well
  above .5: more public accounts, longer sittings, mostly new learners), and almost half of the test-period ends are
  censored (follow-up shorter than 14 days). Reading: lack of power plus a population shift, not evidence that the gain
  disappears.
- **E10**: the 3-seed note of the review does not change E6 (tuned settings with one seed are as good, c02s).
  Mixed-logit estimates by simulated ML with 500 draws; no Biogeme cross-check was run (time); the LR p-value uses a
  conservative chi-square with 2 df (variances on the boundary under the null).
- 39_tuning chose the same setting in all 5 outer folds after the momentum fixes (2 settings before).
- **D11 (protocol deviation, E12)**: the lockbox result is NOT the project protocol (5-fold learner CV + temporal
  split). It is one 80/20 learner split (seed 20272), models trained on 80% of learners. Its AUCs are not comparable
  with the CV AUCs of the other sections (different test learners, less training data); only comparisons within the
  lockbox (chosen vs paper vs momentum on the same 107 learners) are valid. The protocol-conform headline is E8 (CV).
  The candidate chosen by E12 (item-text scalars added) has not been evaluated with the full protocol.

### Critical review of the report and E13 (24 Nov 2026)
An internal reviewer (scholar-evaluation framework) graded the report about B: sound methods, overclaimed
interpretation. The report was rewritten (version 3): full SHAP direction count, "no evidence" wherever an interval
includes 0, choice models described as descriptive, Biogeme non-convergence stated, deviations box (D9-D11), limitations,
verified references. E13 (plan.md, written before computing): the E12 candidate under the full protocol, paired
subgroup differences, CI for the abandonment AUC gain; numbers in wp3_summary.md.

## E14 answer history from WP1 (13 Dec 2026), reading
- Source: WP1 Package 1b (typed / submitted flags carried its only gain, at exit time). Moved to display time with
  `scripts/answer_history.py` (counts and timestamps only, no text; a submission on view j is used for view k only if
  stamped before display_k). 6 synthetic tests in `tests/test_answer_history.py`.
- Result (`output/answer_history_e14.json`): **no evidence**, pass rule failed. CV: improved + AH vs improved −0.0004
  [−0.0012, +0.0003]; real vs shuffled AH −0.0000. Temporal: −0.0021 [−0.0040, −0.0005] (slightly worse). The
  previous-view flags get zero SHAP (ranks 124–127); share submitted and number typed agree with the expected sign,
  views since last submission is opposite. No AH column in the SHAP top 10 (leakage check passed).
- Descriptive: end rate at k >= 2 is 7.2% after a view with a known submission vs 7.9% without.
- Reading: WP1's effort gain is information about the current view, available only at its exit; effort on earlier
  views adds nothing once momentum is in the model. Consistent with WP1's leakage caveat. Not added to the final model.

## E15 previous-answer meaning (13 Dec 2026), reading
- WP1 answer embeddings (2,180 typed views, all joined; file outside the repo via ANSWER_EMB_DIR, no text read).
  9,882 views have an earlier answer known at display (589 ends).
- Result (`output/prev_answer_e15.json`): **no evidence**, pass rule failed. CV: improved + E15 vs improved −0.0004
  [−0.0017, +0.0008]; vs shuffled embeddings +0.0010 [−0.0006, +0.0027]; on views with an earlier answer −0.0009
  [−0.0043, +0.0026]. Temporal: −0.0018 [−0.0049, +0.0010]. Not added to the final model.
- Together with WP1 (packages 1, 1b, 1c), E13a (+0.002) and E14: no evidence that text meaning (item or answer) or
  answer effort history improves display-time prediction once momentum and tuning are in.

## E16 learner segments and the x3.7 (14 Dec 2026), reading
- Deviation D12: a fourth mixed-logit variant without "log views per sitting" was added AFTER seeing the first run,
  because that trait restates the outcome (short sittings = stopping early; correlation with the posterior propensity
  -0.79). Reported next to the planned variants.
- (a) Random STOP constant: OR +-1 SD 3.74 (base) -> 1.66 with all learner traits (85% of its variance), but -> 2.58
  (48%) without sitting length. Remaining traits: having graded answers at all (-0.78 per SD) and accuracy (-0.26 per
  SD) go with stopping less; account class, device, custom lesson, pace and evening share show no clear association.
  "Having graded answers" is partly exposure (learners who stay longer meet graded exercises): read with care.
- (c) No natural learner types: silhouette 0.26 at k = 2 and about 0.14 for k = 3..6. k = 2 separates 34 guest /
  unknown-device learners (50% of their sittings end in abandonment vs 30%) from the other 253. New section OR in the
  large segment 3.07 [2.30, 4.11]; the small segment's intervals are too wide to read.
- (d) The first-sitting classifier is trivially perfect (the segments are defined by account and device, known at the
  start): not informative.
- Reading: the x3.7 is mostly how long learners keep going, and partly whether and how well they answer exercises;
  who they are (account, device, time of day) explains little. Personalisation should use in-session behaviour.

## E17 latent class logit (14 Dec 2026), reading
- BIC: C=1 9383.1, C=2 9364.8, C=3 9358.5 (smallest class 3%, below the 5% rule), C=4 9371.9 -> C=2 retained as
  planned. Mean maximum posterior 0.80. 476 learners, 15,820 views.
- Class A (76%, 421 assigned): mean P(stop) per view 5.4%; new section OR 2.86 [2.02, 4.05]; sittings 33% completed,
  22% paused, 46% abandoned.
- Class B (24%, 55 assigned): STOP constant OR 3.60 [2.76, 4.70] vs A; mean P(stop) per view 15.4%; new section
  OR 0.69 [0.10, 4.78] (no evidence of a section effect); sittings 6% completed, 25% paused, 69% abandoned; shorter
  sittings and fewer graded answers (z -0.69 and -0.43), otherwise similar account, device, guest and evening shares.
- Reading: the continuous x3.7 of E10 can be described as about one learner in four who stops about 3.6 times more
  readily per view and not at section boundaries. Who they are (account, device, time) does not distinguish the
  classes; how they behave in the sitting does (descriptive; sitting length restates the outcome, D12).

## E18 course-guided checks (15 Dec 2026), reading
- (b) Learning curves: test AUC still rising at 100% of training learners (improved .726 -> .742 -> .759 -> .771 -> .776
  for 10/25/50/75/100%; paper .672 -> .755); training-test gap shrinking (improved .965 -> .833). Variance-limited:
  more learners should still help. The improved (more regularised) model is ahead at every size, most at small sizes.
- (c) GMM BIC keeps falling up to the largest K tried (diag 6, full 4) with negative values: components lock onto the
  binary traits (guest, device), not interpretable types. With k-means silhouette 0.26 and PCA 2 components = 25% of
  variance, no low-dimensional learner types. PC1 = guest / unknown device / rushed and fast; PC2 = many sittings and
  videos vs custom lessons and long sittings.
- (d) Early warning at screen 3 (1,021 sittings, 430 learners, early-quit rate 31%): AUC profile logistic .538
  [.492, .578] (chance), display logistic .566, improved GB .616 [.577, .656]; GB minus profile +.079 [.038, .127].
  Top 20%: precision 43% (base 31%), recall 28%. Only 8% of these sittings belong to high-stop-class learners (11% of
  flagged): most early quitters have already left before screen 3.
- (e) By E17 class: sittings with a typed answer 49% (low-stop) vs 24% (high-stop); return after a non-completed
  sitting 37% vs 28% (posterior-weighted). Links WP1 (typing) and WP2 (return) to the WP3 classes.

## E19 bridge with WP2 (16 Dec 2026), reading
- WP2 rows reproduced exactly with Cécile's 71_wp2_features.py taken from main (1,023 ends, 406 learners, leakage
  checks OK).
- (a) Where the learner stopped, added to the WP2 11-feature logit: no evidence of a better AUC (.730 -> .731,
  +.001 [-.010, +.011]; calibration slope .88 -> .85, difference CI [-.09, +.04]). But the coefficients carry the E5
  finding into WP2: stopping mid-lesson goes with returning (middleness OR 5.38, p = .014, learner-clustered SE), and
  stopping at a new section with returning less (OR 0.56, p = .08, weak). Progress is known for 58% of the ends.
- (b) WP2's history features do not help the early warning at screen 3: profile + history .555 vs profile .538
  (+.017 [-.008, +.046]); GB + history .619 vs GB .616 (+.003 [-.004, +.010]).
- The two E17 classes have almost the same history (first sitting .63 vs .66, trial lesson .42 vs .43, log frequency
  .36 vs .28, log other lessons .26 vs .17).
- Reading: who the learner is predicts whether they come back (WP2) but not when they stop within a sitting (WP3);
  where in the lesson they stop shapes both the stop (WP3) and, as a coefficient, the return (WP2).

## Joint course report (16 Dec 2026)
- `paper/course/report.tex` (IEEEtran, 4 pages + ethics, references, appendices) combines packages 1-3. Every number is a
  macro written by `paper/course/make_report_macros.py` from the aggregate result files (WP1/WP2 files are read from
  origin/main when absent from this branch). No new analysis was run for it.
- Anonymity: the platform is "Ariadne"; the operator is "the platform operator". The real company name still appears on
  main in package 1's appendix/slides/README/.env.example/llm_ratings.py and in report_wp2/wp2_report.tex line 115;
  these must be replaced by their authors before submission.
- The AI-usage appendix has a red placeholder for packages 1 and 2 (their authors must describe their own use).
- Data version (16 Dec): the committed `paper/macros.tex` and base outputs on main come from the internal data of the
  original paper (18,755 views, 543 learners); all three packages ran on the de-identified research share (17,436
  views, 535 learners). `make_report_macros.py` therefore copies the base numbers from the macros of the same
  research-share run and asserts they match package 1's view count; the report no longer inputs `paper/macros.tex`.
- Ethics section: a teammate's draft, cut to one risk (acting on wrong or unequal flags). The text-privacy part moved to
  Appendix A. Its "top 10% catches 42%" became the research-share value (41%, `decRfTenRecall`); main's value is 43%.
- Report PDF: `paper/course/report.pdf` is matched by `*.pdf` in .gitignore and must be added with `git add -f`.
