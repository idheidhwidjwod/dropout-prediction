# N3 analysis plan (written 15 Oct 2026, before any model was fitted)

Data shapes were inspected before writing this plan (row counts, missingness, gap distribution, a feasibility test
of the PostHog-to-production chunk match); no outcome model, importance or end-type tabulation had been run.

## Unit of analysis and outcome
- **Chunk view**: one `chunk_exited` row with a session id (`attempt`) in `clean/posthog/events/chunk_exited.csv`.
- **Lesson attempt** (`attempt`): can span days (first and last chunk exits weeks apart), so it is not a sitting.
- **Sitting** (the "session" of the hazard model): consecutive chunk exits of one lesson attempt with no gap longer
  than 30 minutes. Sensitivity: 10 and 60 minutes.
- **Hazard outcome** at chunk view k of a sitting: `end = 1` if no further chunk exit follows in the same attempt within
  30 minutes (k is the last view of the sitting). Discrete time = the view number within the sitting.
  Rows whose 30-minute window runs past the export end are censored (no label).
- **End type** (RQ3) of a sitting end:
  - *completed*: a `lesson_completed` event of the same learner and lesson between the sitting's first view and
    30 minutes after its last view;
  - *paused (returned)*: not completed, and the same learner exits a chunk of the same lesson later (same or new attempt);
  - *abandoned*: neither, and at least 14 days of follow-up remain before the export end;
  - *censored*: neither, fewer than 14 days of follow-up (excluded from end-type models; sensitivity: counted as abandoned).
  Validation: for attempts matched to the production `lesson_attempts` table, compare against `ended_reason`.

## Sample and exclusions (stated once, with counts)
Start: chunk exits with a session id (all after the 21 Aug 2026 telemetry fix). Drop: `learner_known = False`;
`account_class = research_participant` (study participants, per BRIEF); `lesson_class = research_study` (the RCT
lessons ran under study instructions); rows without a lesson label (`lesson_class = unknown`). Attempts carrying
more than one learner hash (identity merges) are assigned to their modal learner.

## Features (only information available at the exit of view k)
- **Position**: view number in sitting, chunk index within subsection (`ci`), subsections started in the sitting, view
  number in the attempt, prior sittings on this lesson, try number (`attempt_no`).
- **Interaction, current view**: log engaged dwell, log wall time, log generation wait (`busy_ms`), focus ratio;
  graded submissions, correct, wrong, pending (open answer), first-try wrong, retries, skips, answer changes; video
  started and max watched share; media events; tutor question, pulse check, character summoned; role-play turns.
- **Interaction, history in sitting**: cumulative wrong / correct / skips / retries, running accuracy, consecutive
  wrong streak, elapsed sitting minutes, mean dwell of the last three views relative to the sitting mean.
- **Content**: PostHog modality of the view; from the production match (lesson + nearest submission time within 5 s):
  fine modality, authored (premade) vs generated, item length (characters of the item as shown), number of options,
  embedded media; a `matched` flag; lesson-level authored share and number of subsections, template language and
  lesson type. Match rates are reported at chunk and session level.
- **Context**: account class, device, country group, lesson class, hour of day and weekday (UTC), enrolment source.
- Not usable: tab-hidden events exist only as session totals (would leak the future); excluded and stated.

## RQ1 models (discrete-time hazard on the person-period table)
M0 position-only life table (baseline); M1 L2-logistic hazard; M2 grouped-time proportional hazards
(Prentice-Gloeckler, complementary log-log GLM with position strata) as the Cox-type model; M3 gradient-boosted hazard
(HistGradientBoosting); M4 random-forest hazard; M5 GRU over the view sequence of the sitting (per-step hazard).
Hyper-parameters fixed in advance (no outer tuning); GRU early-stops on an inner learner-grouped validation split.
Seeds: 20271 for folds, three model seeds for stochastic models (averaged predictions).
Splits: (a) 5-fold learner-grouped cross-validation (no learner in both train and test);
(b) temporal split: train on sittings that start before the date at which 70% of views are observed, test on later
sittings; reported for all test learners and for learners unseen in training.
Metrics: person-period ROC AUC (primary), AUC for "ends within h views" h = 1, 3, 5 (score = hazard at k), Brier score,
integrated Brier score over h = 1..10 (constant-hazard extrapolation from view k, the same rule for every model),
log loss, calibration intercept and slope, reliability curve. Uncertainty: 1,000 learner-cluster bootstrap resamples
for AUC and for AUC differences against M1.
Expectations (not confirmatory hypotheses): every learned model beats M0; M3 is at least as good as M1; the GRU adds
little on short sequences.

## RQ2 drivers
Feature families: position, interaction-current, interaction-history, content, context. Grouped permutation importance
(AUC drop, 5 repeats) on M3 out-of-fold; family-only and leave-one-family-out ablations; SHAP (TreeExplainer) on M3
fitted to the full sample for direction. Early (views 1-3 of a sitting) versus late (view 4 on) importance on the
corresponding subsets; content-match sensitivity: refit on matched views only.

## RQ3 leave types
Distribution of end types; cause-specific hazard models (M1, M3) for abandonment and for pause-then-return, with the
same CV; at the sitting-end level, a classifier for return vs abandonment among non-completed ends (features at the
last view plus sitting summary), AUC with learner-grouped CV; comparison of SHAP directions across the two causes.
Sensitivity: censored ends as abandoned; 14-day follow-up varied to 7 days.

## Reporting
All numbers via `paper/macros.tex`; one sample; non-significant = "no evidence of".

## Package 1: item meaning (added 8 Dec 2026; choices fixed before the final test)
Question: does the meaning of the learner-visible item text improve the display-time hazard models (M3 GB, M4 RF)?
- Text: one vector per unique item text (14,117 texts), Azure OpenAI text-embedding-3-small (1,536 numbers),
  only item text sent (NDA-approved endpoint, Switzerland); views without text get zeros.
- Design: develop on sittings before the 70% time cut (learner-grouped 5-fold CV), then test once on later
  sittings, the paper's temporal split. Choice locked in a file before the test.
- Versions tried in development: PCA 16/32, lesson mean, lesson + item, logistic text risk score (C 0.01, 0.1),
  one-hidden-layer network score (16, 64 units), whole vector. Each with a shuffled-text control.
- Pass rule (both models): 95% learner-bootstrap interval of final − base and of final − shuffled above 0.
- Chosen: emb_K16 (largest mean development gain; GB +0.0076, RF −0.0002).
- Result: no evidence. GB −0.006 [−0.021, +0.009], RF −0.004 [−0.010, +0.002].
  The whole vector lowered AUC by about 0.013 in development; the network score did no better than the logistic one.
  Everything is in `semantic_analysis/`: `embeddings.py`, `p1_item_meaning.ipynb`, `results/p1_item_meaning_azure.json`.

## Package 1b: learner answers and effort (added 8 Dec 2026; choices fixed before the final test)
Question: does what the learner typed, or how much and how fast, improve the exit-time hazard models (M3 GB, M4 RF)?
- Text: typed answers from `prod/activities.jsonl` (answer, answers, questions), kept if submitted between display and
  exit + 2 s (92% of submissions are stamped within 2 s of the exit). 2,180 views with text (85 ends), 2,157 unique texts,
  same Azure model; sending learner answers was approved on 8 Dec 2026.
- Baseline: exit-time features. Against the display-time base, "no submission" leaks the outcome
  (views without a submission end 16.5% of the time, with one 6.5%).
- Versions: meaning (PCA 16/32, logistic score C 0.01/0.1), effort (typed, submitted, log chars, log words,
  log time to submit, chars and time relative to earlier views in the sitting), flags (typed, submitted), meaning + effort.
  Shuffled-text control for each, except flags.
- Same design and pass rule as Package 1.
- Chosen: emb_K32 (best mean development gain among meaning versions; GB +0.0029, RF +0.0016), and flags added as a
  third question because they carried the effort gain in development (GB +0.011, RF +0.008).
- Result: no evidence for answer meaning (GB +0.001, RF +0.002). Meaning + effort, RF +0.013 [+0.003, +0.024], is the
  effort part: vs shuffled text +0.002. Flags: GB +0.006 [−0.004, +0.016], RF +0.008 [+0.002, +0.015], fails "both".
  Effort beyond flags ≈ 0. Files: `semantic_analysis/p1b_answer_meaning.ipynb`, `results/p1b_answer_meaning_answers_azure.json`.

## Package 1c: quit within the next 3 views (added 8 Dec 2026; choices fixed before the final test)
Question: on a view that does not end the sitting, does the typed answer predict that the sitting ends within the next 3 views?
- Rows: views with end = 0 (15,856). Target: the sitting ends at view k+1, k+2 or k+3 (3,140 positives, 19.8%).
- Inputs, versions, controls, design and pass rule as Package 1b (exit-time baseline, refit on this target).
- Development: base AUC GB 0.668, RF 0.699; no version passed. Chosen: emb_K32 (GB +0.0043, RF −0.0015; best mean).
- Result: no evidence for any question (base GB 0.636, RF 0.661). Answer meaning GB +0.011 [+0.001, +0.021] but +0.002 vs
  shuffled text, RF +0.000. Meaning + effort GB +0.008, RF +0.002. Flags GB −0.003, RF +0.004 [+0.001, +0.006], fails "both".
  Files: `semantic_analysis/p1c_next3.ipynb`, `results/p1c_next3_azure.json`.

---

# Extensions (course team, written 4 Nov 2026, before any extension model was fitted)

The plan above is frozen and unchanged. This section pre-registers the course team's extensions. State of knowledge
when it was written: the full pipeline had been rerun on the research share (NOTES.md, "Reproduction on the research
share"); for the new features only *coverage* was inspected (share of sitting ends where each feature is defined, and its
spread). No new feature was cross-tabulated with any outcome and no model containing a new feature was fitted.

## E0 Common rules
- **Data**: Ariadne research share level B, `levelB_2026-10-15` (deviation D8). All baselines below are the values
  reproduced on this sample, not the paper's values: M3 display CV AUC .754, M4 .761; return vs abandonment GB .708
  (95% CI .641 to .765; 1,023 ends of 406 learners).
- **Protocol** (unchanged): 5-fold learner-grouped CV (seed 20271) and the temporal split (train on sittings starting
  before the 70% view quantile, test on later sittings). Stochastic models average seeds 1 to 3. Hyper-parameters are
  those of the existing scripts, fixed a priori; no tuning loop.
- **Uncertainty and decisions**: 1,000 learner-cluster bootstrap resamples of out-of-fold predictions. A difference
  counts only if its paired 95% CI excludes 0; otherwise it is reported as "no evidence of". Each extension has one
  **primary** comparison (below); everything else is secondary and reported as exploratory.
- **Leakage rule**: a feature for a prediction made at time t may only use events with time stamps before t, and no
  table filled after the fact. Statistics learned from other learners (typical lengths, embedding projections) are fitted
  on the training fold only. After fitting, the top-10 SHAP features of every new model are checked for bookkeeping fields.
- **Privacy**: item texts are embedded locally; no data is sent to an external service. Only learner-visible item text
  is used (the HIDDEN key list of `textfeat.py`: no answer keys, rationales, expected answers, grading criteria). Learner
  answers and transcripts are never read. Embeddings are cached in `analysis/cache/` (git-ignored).

## E1 Item-text semantic embeddings at display time (core)
Motivation: the 26 Oct ablation (`35_text.py`) used character n-gram TF-IDF/SVD, which captures surface form, and found
no gain. E1 asks whether a *semantic* representation of the item about to be shown adds information.
- **Representation**: `intfloat/multilingual-e5-small` (sentence-transformers, run locally on CPU; lessons are en/fr/de),
  input `"passage: " + item_text(chunk)`, mean-pooled, L2-normalised; reduced to 16 dimensions by PCA fitted on the
  training fold's unique item texts (same K as 35_text.py). Views without text get -1 (as in 35_text.py).
- **Models**: M3 (primary) and M4 (secondary), display moment, base = paper display feature set.
- **Configurations**: (a) base; (b) base + text scalars (`content_text` family); (c) = (b) + E5-PCA; (d) = (c) with
  the embedding rows permuted across views (shuffled control); (e) = (b) + TF-IDF/SVD (the 26 Oct embedding, for a
  head-to-head on identical folds).
- **Primary comparison**: M3 (c) vs (a). **Success** = paired CV AUC difference > 0 with 95% CI excluding 0 **and**
  (c) vs (d) CI excluding 0 (the gain must come from the content, not from the text identifying the lesson).
  The brief's threshold is also reported: the gain must exceed the item-level content effect of the reproduced model
  (leave-out of item-level content columns, paper value -.006).
- **Secondary**: (c) vs (e); temporal split; early (views 1 to 3) vs late; matched views only; permutation importance
  of the embedding block; same comparisons for M4.
- **If E1 fails**: report as "no evidence that the semantic content of the item adds discrimination beyond length,
  modality and lesson-level content", with the intervals.

## E2 Return versus abandonment at the sitting end (core)
Population and label as in `40_rq3.py`: non-completed, non-censored sitting ends; y = 1 if paused (the learner later
views the same lesson), 0 if abandoned. Prediction moment = the end of the sitting (last view left), so all views of the
sitting may be used. New features never use the last view's own dwell (censored by the leave); S0 keeps it unchanged so
that the baseline stays comparable with 40_rq3.py.
- **Feature sets** (each added on top of the previous one):
  - **S0 baseline** = current 40_rq3.py set (exit-time features of the last view + 6 sitting summaries).
  - **S1 learner history** (brief): earlier sittings of the same learner on *any* lesson whose outcome was already known
    before this sitting's end (a paused sitting counts only after the return happened; an abandoned one only after its
    14-day window closed): number of such sittings, share resumed, median earlier return delay (log hours), number of
    other lessons started, time since the previous sitting, prior sittings on this lesson.
  - **S2 psychology-inspired** (theory-driven, motivation in the proposal):
    - *Interruption (Ovsiankina)*: progress through the current subsection at the end = (position + 1) / typical
      subsection length, the typical length being the median number of rounds at this lesson and subsection position in
      the training fold (fallback: lesson median, then global); flag "ended at or after the typical end"; flag "last
      item attempted but not solved" and "video stopped before the end".
    - *End valence (peak-end)*: outcome of the last graded answer in the sitting (correct / wrong / no graded answer);
      share correct among the last three graded answers; peak wrong streak in the sitting.
    - *Struggle (flow / wheel-spinning)*: retries in the sitting; wrong answer later followed by a correct one
      (resolved confusion) vs wrong answer never followed by a correct one.
    - *Regularity (habit)*: active days in the 14 days before the sitting start; sitting starts within ±2 h of the
      learner's median earlier start hour (undefined without history).
    - *Disengagement (timing)*: among the views of the sitting before the last one, the number with dwell more than
      2 SD below or above the learner-independent expectation given modality and log text length (expectation fitted on
      the training fold).
- **Models**: L2 logistic (standardised, C .1), HistGB (as 40_rq3.py), random forest (300 trees, min leaf 20), plus
  the position-only baseline. Same learner-grouped folds as 40_rq3.py.
- **Confirmatory comparisons** (two, both GB, paired learner-bootstrap differences):
  - **E2a (brief)**: S0+S1+S2 vs S0. Success = 95% CI excluding 0 (the classifier beats the reproduced .708).
  - **E2b (psychology, RQ4 below)**: S0+S1+S2 vs S0+S1, i.e. do theory-derived signals add beyond the learner's history?
    Success = 95% CI excluding 0. Because there are two confirmatory tests, the 97.5% interval (Bonferroni) is also
    reported; a claim that relies on the 95% but not the 97.5% interval is worded as tentative.
- **Secondary**: S0+S1 vs S0; grouped permutation importance per
  psychology sub-family (interruption, end valence, struggle, regularity, disengagement) with fold ranges; logistic and
  RF with the same sets; SHAP direction of the S2 features (descriptive, not causal); temporal split on sitting ends.
- **Calibration** (missing in 40_rq3.py): Brier score, calibration intercept and slope, reliability curve for every
  model; for logistic and GB also an isotonic recalibration fitted inside training folds.
- **Expected directions** (stated a priori, not confirmatory): more history of returns -> more likely to return; ended
  mid-subsection -> more likely to return; ended on a correct answer -> more likely to return; more regular study ->
  more likely to return; unresolved struggle and abnormal dwell -> less likely to return.
- **Interpretation limits**: associations only; no claim that changing a feature would change returning.

## E3 Label sensitivity (optional)
Grid: sitting gap 10 / 30 / 60 min x abandonment follow-up 7 / 14 / 21 days (9 builds via `GAP_MIN`, `FOLLOW_D`, `TAG`).
Per build: view, sitting and learner counts; leave-type shares; display CV AUC of M0, M1, M3, M4. **Question**: does
the model ranking (M4 >= M3 > M1 > M0) and the main RQ3 share (majority of non-completed ends followed by a return)
hold in every cell? Reported as a table; no new hypothesis test.

## RQ4 Psychology of leaving (course team; motivates S2 in E2 and the family in E4)
**RQ4.** Do signals derived from established psychological mechanisms (monotony and boredom, fatigue, natural stopping
points and goal progress, effort cost, unresolved error and frustration, timing-based disengagement, interruption and
resumption, end valence, habit) predict (a) *when* a learner leaves a sitting, beyond the paper's display-time features,
and (b) *whether* a learner who stopped comes back, beyond their history? Which mechanisms carry the signal?
Theories are used to choose features and to state expected directions in advance; the analysis is observational and
makes no causal claim. Mechanisms with known replication failures (ego depletion; the Zeigarnik memory advantage, as
opposed to the Ovsiankina resumption tendency) are not used as explanations.

## E4 Psychological momentum family in the display-time hazard model
A new feature family `momentum`, added to the display feature set of M3 (primary) and M4 (secondary). Every feature for
view k uses only the item about to be shown and views 1..k-1 of the sitting (plus earlier sittings where stated);
statistics learned across learners are fitted on the training fold only. Expected direction on the hazard of ending at
view k in brackets.
- **Monotony / novelty**: (A1) length of the run of consecutive views with view k's logged modality, including k, and of
  the run of passive views (text, multimedia, diagram) [+]; (A2) view k's modality appears for the first time in the
  sitting [-]; (A3) semantic redundancy: maximum and mean cosine similarity between the E1 embedding of k's item and
  those of views 1..k-1 in the sitting, -1 when undefined [+].
- **Fatigue**: (B1) elapsed minutes and view number of the sitting, each divided by the median of the learner's earlier
  sittings, shrunk towards the training-fold population median with weight n/(n+3) for n earlier sittings [+];
  (B2) OLS slope of log dwell over views 1..k-1 for k >= 4, else 0 with an indicator [- slope = +hazard].
- **Stopping points and progress**: (C1) view k opens a new section (section order changes from view k-1) [+];
  (C2) lesson progress p = subsections started / lesson subsections (both known from the lesson plan), and
  middle-ness 0.5 - |p - 0.5| [p: -, middle-ness: +]. Views remaining in the subsection are NOT used (subsection length
  is decided adaptively during the lesson).
- **Effort cost**: (D1) expected cost of k = training-fold median log dwell for k's (modality, item-length tercile) cell;
  effort jump = cost(k) - mean expected cost of views 1..k-1; interaction effort jump x B1 [+];
  (D2) readability of k's text: mean sentence length, mean word length, type-token ratio (computed locally) [+].
- **Error and frustration**: (E1m) state of the last graded view before k: resolved error (first try wrong, final
  correct), unresolved error (final wrong, or skipped after a wrong try), correct first time, pending LLM verdict, none
  [unresolved: +; resolved: 0 or -]; only verdicts whose event time precedes k's display are used;
  (E2m) exponentially weighted accuracy over graded views 1..k-1 (half-life 3 graded views) and wrong answers in the
  current subsection [accuracy: -]; (E3m) view k is graded and follows an unresolved error [+].
- **Timing-based disengagement**: (F1) residual of log dwell at k-1 against the training-fold expectation for its
  (modality, item-length tercile) cell, signed, plus a flag for residual < -1 SD (rapid response) [flag: +];
  (F2) number of rapid responses among views 1..k-1 [+].
- **Waiting**: (G1) cumulative and maximum generation wait over views 1..k-1 and wait share = cumulative wait /
  elapsed time [+]. The meaning of `busy_ms` (wait before the view is shown vs during it) is not documented; it is asked
  of the data owner and recorded in NOTES.md. Only waits of views before k are used, as in the existing `prev_log_busy`.
- **Confirmatory comparison (E4)**: M3 with the display set + `momentum` vs M3 with the display set, CV AUC, paired
  learner-bootstrap difference. Success = 95% CI excluding 0.
- **Secondary**: the same for M4 and on the temporal split; early (views 1 to 3) vs late; grouped permutation
  importance per mechanism (monotony, fatigue, stopping points, effort, error, timing, waiting) with fold ranges;
  leave-one-mechanism-out refits; SHAP direction of each feature compared with the expected sign (reported as agreeing,
  opposite, or no clear direction). A3 is reported both with and without the other E1 configurations, so that its
  contribution is not confused with the item-embedding gain of E1.
- **Realistic expectation** (not a hypothesis): position is already the strongest family and several constructs are
  partly present in existing columns, so a small overall gain is expected; the per-mechanism attribution is the main
  descriptive result.
- **Implementation decisions (18 Nov 2026, before any momentum model was fitted)**:
  - C2 uses the official lesson structure from `content/skills/**/*.json` (number of subsections per section, known
    before the lesson starts) and the view's section and subsection order from `prod/generations.csv`; views of
    lessons without a structure file (try-out samples, personal lessons) get -1 and an indicator. The existing column
    `lesson_n_subsections` is not used for C2: it counts distinct subsection labels, which are unique per generation, so
    it measures the number of generations of a lesson rather than its length (logged in NOTES.md, not changed).
  - A3 (semantic redundancy) depends on the E1 embeddings and is added in a second step, reported separately; the
    confirmatory E4 comparison uses the momentum family without A3.
  - D2 uses the existing text scalars (`text_lix`, `text_sentences`, `log_text_words`) of k's item; no new text is read.

## E5 Leaving as a choice: nested logit at display time (course team, written 18 Nov 2026, before fitting)
Interpretable counterpart of E4. At each view k the learner is treated as choosing among four outcomes: **continue**
(C, not the last view), or the sitting ends at k as a **pause** (P), an **abandonment** (A) or a **completion** (F).
Sittings with a censored end type are excluded (as for the cause-specific hazards). P and A share a nest STOP with
nest parameter lambda in (0, 1]; C and F are singletons. lambda < 1 means pause and abandonment share unobserved
factors, i.e. they behave like one "stop" decision that later splits.
- **Honest reading**: whether a stop becomes a pause is only known afterwards, so the P/A level models what a stop turns
  into, not a conscious choice at k. Coefficients are associations, not levers.
- **Utilities**: V_C = 0 (reference); V_j = ASC_j + beta_j' x for j in {P, A, F}, alternative-specific coefficients
  (the attributes describe the learner and the situation, not the alternatives). x (standardised on the training
  fold): view number k (capped at 30), first-view indicator, position in subsection `ci`, logged modality of k
  (text / interactive or exercise / media / other), guest account, prior sittings on the lesson > 0, and the E4
  momentum features B1, C1, C2 (progress and middle-ness), D1 effort jump, E1m unresolved and resolved error,
  E2m recent accuracy, F2 rapid responses, G1 wait share, A1 same-modality run. Estimated by maximum likelihood with
  Biogeme; a multinomial logit (lambda = 1) is fitted as reference.
- **Outputs**: (1) coefficients with 95% intervals from 200 learner-cluster bootstrap refits of the full-sample model
  (200 rather than 1,000 because each refit is costly); (2) sign of each momentum coefficient for P and A compared with
  the E4 expected direction (agree / opposite / interval spans 0); (3) trade-offs: beta_x / beta_k, read as "this
  signal weighs as much as N extra views", reported only when both intervals exclude 0; (4) lambda and a likelihood-ratio
  test against the multinomial logit; (5) out-of-fold P(stop) = 1 - P(C) under the same 5 folds, AUC for `end`, and
  P(A) and P(P) AUCs for the cause-specific targets, on the non-censored rows.
- **Price of interpretability**: AUC(M4) - AUC(nested logit) for `end` on the same rows, learner-bootstrap 95% CI
  (1,000 resamples); also against M1 (the draft's main-effects logistic hazard). Descriptive; no success threshold.

## E6 Hyperparameter tuning of M3 with nested cross-validation (exploratory, written 18 Nov 2026, before fitting)
Question: does tuning the gradient-boosting settings add anything beyond the fixed settings of the draft
(learning rate .05, 300 iterations, 15 leaves, min_samples_leaf 40, l2 1)? Feature set: display set + `momentum` (E4).
- **Nested CV**: the outer folds are the usual 5 learner-grouped folds (seed 20271). Inside each outer training set, a
  3-fold learner-grouped inner CV (same seed) scores each candidate setting by inner AUC; the fold-fitted momentum
  features are refitted on each inner training part. The best setting is refitted on the whole outer training set
  (seeds 1-3 averaged, as for M3) and scored on the outer test fold, which the search never sees.
- **Search**: 40 settings drawn at random (seed 20271) plus the draft setting, from learning rate {.02, .03, .05, .08,
  .1}, iterations {150, 300, 500, 800}, leaves {7, 10, 15, 23, 31}, min_samples_leaf {20, 40, 80, 160}, l2 {0, .3, 1, 3,
  10}, share of features per split {.5, .75, 1}. Inner fits use one seed.
- **Comparison**: tuned vs draft setting, same features, out-of-fold AUC, paired 1,000-resample learner bootstrap.
  Temporal split: the same search on the temporal training part (inner 3-fold learner CV), scored on the test part.
  Also reported: the setting chosen in each outer fold (stability) and inner vs outer AUC (optimism of the search).
- **Expectation** (not a hypothesis): a small gain at most (about .005); no evidence of a gain is a plausible result
  and means the draft settings are adequate. Exploratory: not a confirmatory comparison.

## E7-E12 Second round (course team, written 24 Nov 2026, before any of these computations)
Six additions, all on the laptop (no GPU, no paid API). E7, E8, E9, E11 use the usual protocol (5-fold learner CV,
seed 20271, temporal split, 1,000 learner-bootstrap CIs). E10 is a choice-model extension. E12 is a free search for a
better model, evaluated once on a held-out lockbox.

### E7 Why does the gain vanish on the temporal split? (descriptive)
Compare the temporal training part (sittings starting before the 70% view quantile) and test part: share of guests,
of first sittings, of lessons and of learners not seen in training, distribution of k and of end types; adversarial
validation (gradient boosting predicting "test period" from the display features, learner-grouped CV AUC; AUC near .5
means no shift); AUC of the base and momentum models on test learners seen vs not seen in training, and by month.
No hypothesis; the result is reported as the most likely explanation, with numbers.

### E8 One cumulative number
Paper M3 (display set, draft settings; cached out-of-fold predictions) vs M3 with momentum and the per-fold settings
chosen by E6 (refitted with seeds 1-3 on the same folds), CV AUC and temporal split, paired bootstrap difference. Not a
new test: it summarises E4 + E6 in one comparison.

### E9 Decision value of the improved model
Abandonment target (cause-specific, censored sittings excluded, as 45_decision.py): M3 with momentum and tuned
settings (setting chosen most often in E6) vs the paper's M4 and M3. When the top 5 / 10 / 20% of views by predicted
hazard are flagged: share of abandonment views caught, precision; difference in share caught with a bootstrap CI.

### E10 Mixed logit: do learners differ in their propensity to stop? (choice model, exploratory)
Level 1 of the E5 sequential logit (continue / stop / complete), same 21 variables, with two random coefficients
drawn once per learner (panel): the STOP constant (general propensity to stop) and the new-section coefficient on STOP,
each normal. Simulated maximum likelihood (in-house torch, 500 standard-normal draws per learner, fixed seed; Biogeme
cross-check if it converges in reasonable time). Reported: means and standard deviations with Hessian-based standard
errors, likelihood-ratio test against the fixed-coefficient logit (boundary-corrected), and the share of learners whose
new-section effect is positive under the estimated distribution.

### E11 Does the model work equally well for everyone? (descriptive)
Out-of-fold AUC of the paper M3 and of the E8 model by subgroup: guest vs registered account, first sitting on the
lesson vs returning, lesson type, device; learner-bootstrap CIs; subgroups under 50 ends are not reported.

### E12 Free search with a lockbox (exploratory; target named by the team: AUC above .80)
- **Lockbox**: 20% of learners, drawn once with seed 20272 (learner-level random split), set aside before any E12
  model is fitted. All E12 exploration uses only the other 80% ("development learners"), with 5-fold learner CV.
- **Candidates** (every candidate tried is logged with its development AUC, not only the best): item and lesson drop-off
  history (fold-fitted, shrunk end rate per (lesson, position in subsection) and per lesson, from training learners
  only); time since the learner's previous sitting and number of earlier sittings on any lesson; the TF-IDF item-text
  embedding of 35_text.py; averages and stacking of gradient boosting, random forest and logistic regression;
  further tuning. New features must be knowable at display time; top SHAP features are checked for bookkeeping fields.
- **Final**: one pipeline is chosen on development AUC, refitted on all development learners and evaluated once on the
  lockbox, together with the paper M3 and the E4 momentum M3 refitted the same way; paired learner-bootstrap CIs on
  the lockbox. The lockbox script refuses to run a second time. The lockbox AUC is the number reported for E12, whether
  or not it reaches .80.
- **Honest caveat**: lockbox learners were part of the CV used to design E4 and E6, so the lockbox is clean only for
  the E12 search itself.

### E13 Follow-ups requested by the critical review (written 24 Nov 2026, before computing)
- **E13a**: the E12 candidate (display set + momentum + item-text scalars, tuned gradient boosting, setting chosen most
  often in E6) evaluated with the full project protocol: 5-fold learner CV (seed 20271) and temporal split, paired
  1,000-resample learner bootstrap against the paper M3 and against M3 + momentum with the same tuned setting (so the
  text contribution is isolated from tuning).
- **E13b**: paired bootstrap differences (improved E8 model minus paper M3) per E11 subgroup, instead of comparing
  overlapping marginal intervals.
- **E13c**: bootstrap CI of the abandonment AUC difference (improved minus paper M4, and minus paper M3) for E9.

### E14 Answer history: does disengagement show before a learner leaves? (written 13 Dec 2026, before computing)
Motivation: WP1 (Package 1b) found that whether the learner typed / submitted on a view carries the only text-related
gain, but only at exit time, where it partly leaks the outcome. E14 moves this to display time, as a psychological
disengagement signal (effort withdrawal precedes leaving), using only answers to EARLIER views of the sitting.
- **Source**: submissions in `prod/activities.jsonl`, counted for view j when stamped between display_j and
  exit_j + 2 s (WP1 rule). For view k a submission on j < k is used only if stamped before display_k. No text is kept or
  embedded: only counts (characters), timestamps and flags.
- **Family AH (8 columns)**, view k: previous view submitted; previous view typed; previous view log characters;
  previous log characters minus the mean over earlier typed views of the sitting; previous log seconds to submit;
  number of typed views so far; share of earlier views with a submission; views since the last submission (k if none).
- **Comparisons** (same protocol: 5-fold learner CV seed 20271 + temporal split, 1,000-resample paired learner bootstrap):
  (a) improved model (E8: display + momentum, tuned setting chosen most often in E6) + AH vs the improved model;
  (b) the same with AH rows permuted across views (shuffle control): (a) is credited to AH only if (a) minus (b) is
  also above 0; (c) improved + AH vs paper M3.
- **Pass rule**: 95% CI of (a) above 0 in CV. Temporal result reported either way.
- **Descriptive**: end rate of view k by "previous view submitted" (views k >= 2) and the SHAP sign of each AH column.
- **Expected directions** (disengagement / sunk effort; SHAP sign, as E4): previous submitted, previous typed, previous
  log characters, previous relative log characters, number typed so far, share submitted: lower stopping hazard (−);
  views since last submission: higher (+); previous log seconds to submit: no prediction.
- Script: `scripts/49_answer_history.py` → `output/answer_history_e14.json` (aggregates only).

### E15 Meaning of the previous answer at display time (written 13 Dec 2026, before computing)
Uses WP1's answer embeddings (Azure text-embedding-3-small, 2,180 typed views; file kept outside the repo, path in
`ANSWER_EMB_DIR` of `.env`; no text is read). Neither WP1 (exit time, next 3 views, return) nor E14 (answer counts)
tested the meaning of an EARLIER answer for the next view.
- **Features (17)**, view k: the most recent earlier view j < k of the sitting with an embedding whose first submission
  (display_j + t_submit_s) is before display_k; its embedding reduced to 16 numbers by PCA fitted on the embeddings of
  the training-fold views only (WP1's chosen size, emb_K16); plus views since that answer (0 and zeros if none).
- **Comparisons**: as E14 (improved E8 model + E15 vs improved; vs the same with embedding rows permuted across the
  typed views, shuffle control; vs paper M3), 5-fold learner CV seed 20271 + temporal split, 1,000-resample paired
  learner bootstrap. Also reported on the views that have a previous answer.
- **Pass rule**: 95% CI of (improved + E15 − improved) and of (E15 − shuffled) both above 0 in CV.
- Script: `scripts/51_prev_answer.py` → `output/prev_answer_e15.json` (aggregates only).

### E16 Who stops easily? Explaining the ×3.7 and learner segments (written 14 Dec 2026, before computing; exploratory)
Request from the meeting: understand why learners differ (E10: odds ratio 3.7 between ±1 SD of the stop propensity),
group learners into interpretable types, and say how the screen could be adapted to each type. Descriptive, not causal.
- **(a) How much of the ×3.7 do observed learner traits explain?** Refit the E10 panel mixed logit (same 21 variables,
  same draws and seed) adding learner-level covariates to the STOP utility: account class (organisation / education /
  guest vs public), device (mobile or tablet / unknown vs desktop), custom lesson, log number of the learner's sittings
  across all lessons, log median views per sitting, overall accuracy, median log dwell (pace), share of evening sittings
  (18:00–06:00). Report the random-constant SD and the ±1 SD odds ratio before / after, and the covariate odds ratios.
  Some covariates summarise the learner's whole history (not display-time): this is an explanation, not a predictor.
- **(b) Individual propensity**: posterior mean of each learner's random STOP constant from the E10 model (weights =
  simulated likelihood of the learner's sequence per draw). Learners with < 10 views are flagged (strong shrinkage).
- **(c) Segments**: k-means on standardised learner-level profiles (the covariates of (a) plus share of rushed views,
  retry rate, tutor-question rate, video share), learners with >= 10 views; k = 2..6 chosen by silhouette, clusters of
  < 20 learners merged into the nearest. Each segment is described by its profile (means), size, stop rate per view,
  shares of sittings that end completed / paused / abandoned, mean posterior propensity, and a per-segment logit
  (STOP vs continue) odds ratio for a new section and for mid-lesson position, with learner-bootstrap 95% CIs (1,000).
- **(d) Can the segment be guessed early?** Learner-grouped 5-fold CV (seed 20271) of a multinomial logistic model
  predicting the segment from information available at the end of the learner's first sitting (context + first-sitting
  behaviour); accuracy and balanced accuracy vs the majority baseline.
- Outputs: aggregates only, no learner ids, no segment under 20 learners. Script `scripts/52_segments.py` →
  `output/segments_e16.json`.

### E17 Latent class logit: are there "quitters" and "stayers"? (written 14 Dec 2026, before computing; exploratory)
Follows E16 (no natural clusters in learner profiles). Instead of a continuum (E10), assume C discrete classes of
learners, found from the stop / continue / complete decisions themselves.
- **Model**: level 1 of E5 / E10 (same 21 variables, non-censored views). Each class c has its own STOP constant and
  its own new-section coefficient on STOP; all other coefficients (STOP and COMPLETE) are shared. Class shares are
  constant (softmax). Panel likelihood: a learner belongs to one class for all their views. Direct maximum likelihood
  (torch L-BFGS), 10 random starts per C, best log-likelihood kept; standard errors from the Hessian.
- **Number of classes**: C = 1..4, chosen by BIC (n = number of learners); a solution with a class under 5% of
  learners is not retained.
- **Who is in each class**: posterior class probabilities per learner; class profiles = posterior-weighted means of the
  E16 learner traits (account, device, custom lesson, sittings, sitting length, accuracy, pace, evening share, rushed
  views, retries, tutor questions, video), stop rate per view, and shares of sittings ending completed / paused /
  abandoned. Classification certainty: mean maximum posterior probability.
- **Reading**: per class, odds ratio of the STOP constant vs the largest class and new-section odds ratio (95% CI).
  Descriptive; sitting length restates the outcome (D12) and is reported but not interpreted as a cause.
- Shared helpers in `scripts/learner_profile.py`. Script `scripts/53_latent_class.py` → `output/latent_class_e17.json`
  (aggregates only, no learner ids).

### E18 Course-guided checks and early warning (written 15 Dec 2026, before computing; exploratory)
Aligned with the CS-433 project-2 grading (baselines, bias-variance diagnosis, unsupervised learning, fairness).
- **(a) Baseline ladder** (no new fit): life table M0, logistic M1, cloglog M2, GRU M5, paper GB M3, forest M4,
  M3 + signals (E4), + tuning (E6/E8); CV AUC with the existing paired CIs.
- **(b) Learning curves (bias-variance, lecture 4b)**: in each outer CV fold, train on 10/25/50/75/100% of the training
  learners (seeded subsample), paper GB (draft setting, display set) vs improved (display + momentum, tuned setting),
  seed 1; test AUC on the outer test fold and training AUC on the subsample. Reading: a gap that shrinks with more
  data = variance (more data helps); flat low curves = bias.
- **(c) GMM + PCA (lectures 10b, 11a/b)**: Gaussian mixtures (diagonal and full covariance, K = 1..6, BIC) on the
  standardised E16 learner profiles (>= 10 views), compared with k-means; PCA to 2 components, map coloured by the
  E17 posterior probability of the high-stop class (binned, bins of >= 3 learners only).
- **(d) Early warning at screen 3**: sittings with >= 3 views; at the display of screen 3, predict an early quit
  (sitting ends by screen 7 and is not a completion). Three models, learner-grouped 5-fold CV (seed 20271):
  profile only (logistic: account class, device, lesson type, earlier sitting on the lesson), all display-time features
  (L2 logistic, C = 0.1), all display-time features + signals (gradient boosting, tuned setting). AUC with 1,000-resample
  learner-bootstrap CIs, share of early quits caught in the top 20% of risk, and share of E17 high-stop-class learners
  (posterior >= .5) among flagged sittings.
- **(e) Links with WP1 / WP2 by E17 class**: share of sittings with a typed answer (WP1 signal) and return rate after a
  non-completed sitting (paused / (paused + abandoned), WP2 target), posterior-weighted.
- Script `scripts/54_course_checks.py` → `output/course_checks_e18.json`; figures `paper/figures/wp3_learning_curve.pdf`,
  `paper/figures/wp3_learner_map.pdf` (binned, no individual points).

### E19 Bridge with WP2 (return vs abandonment) (written 16 Dec 2026, before computing; exploratory)
WP2 (Cécile) models whether a learner returns after a non-completed sitting with an 11-feature logit (AUC .730) and
finds that who the learner is (history, guest, trial lesson) matters more than how the sitting went. WP3 finds the
opposite for stopping within a sitting. Two tests connect the two packages.
- **(a) WP3 -> WP2: does where the learner stopped predict whether they come back?** E5 (level 2) found that stopping
  mid-lesson goes with pausing rather than abandoning. Add three WP3 features of the last view of the sitting to the
  WP2 logit, same rows (1,023 ends), same 5 folds, same unpenalised logit: middleness (expected + for return),
  stopped at a new section (no direction), progress in the lesson (no direction). Report the cross-validated AUC, the
  paired learner-bootstrap difference with the 11-feature logit (1,000 resamples), the calibration slope, and the
  coefficients (learner-clustered SEs). Pass rule: CI of the AUC difference above 0.
- **(b) WP2 -> WP3: do WP2's history features help the early warning at screen 3 (E18d)?** WP2's history at the
  start of each sitting (first sitting, recency, frequency, other lessons, returned before; same definitions, only
  sittings that stopped before the current one started) plus trial lesson, added to (i) the profile-only logistic
  model and (ii) the gradient boosting of E18d; same rows, folds and bootstrap as E18d. Also: posterior-weighted means
  of these history features for the two E17 classes.
- WP2's feature script (71_wp2_features.py) and helpers (wp2_common.py) are taken unchanged from main.
- Script `scripts/55_wp2_bridge.py` -> `output/wp2_bridge_e19.json` (aggregates only).
- Script `scripts/55_wp2_bridge.py` -> `output/wp2_bridge_e19.json` (aggregates only).

## E20 final model against the strongest baseline (17 Dec 2026, written before computing)
Course-report review point: the P3 gain is reported against M3 (GB), but M4 (RF) has the higher baseline AUC.
Compute the paired difference final model minus cached M4, same rows, folds, per-fold tuned settings (E6/E8) and
1,000 learner-bootstrap resamples, in CV and on the temporal split. Report it whatever its sign, in Table I of the
course report next to the gain over M3. No new model, no new tuning. Script `57_rf_reference.py`, output
`output/rf_reference_e20.json`.
