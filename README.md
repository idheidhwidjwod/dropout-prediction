# Leaving Is Not Dropping Out: early warning for where learners leave a generated lesson

> **For the CS-433 graders (EPFL Machine Learning, project 2, ML4Science).** Team: Tudor Kovacs, Christophe Charbonnel,
> Cécile Caen. The course report is `paper/course/report.tex` (built PDF: `paper/course/report.pdf`; numbers in
> `paper/course/report_macros.tex`, written by `paper/course/make_report_macros.py`). It extends the pipeline below with
> three packages: 1, text features (Christophe); 2, return vs abandonment (Cécile); 3, psychology of leaving and learner
> types (Tudor). How to rerun each package: [Extension packages 1-3](#extension-packages-1-3-how-to-reproduce).

Research code and paper sources for a Learning @ Scale 2027 submission (ACM sigconf, research paper).

> **Public copy.** A snapshot of the working repository without its history, made for grading. A few internal details
> were removed: local file paths in notebook outputs, the data provider's name and cloud project ID, and a list of
> organisation and customer names in `NOTES.md`.

**Summary.** On a generative learning platform (called *Ariadne* in this repository and in the paper), a lesson is a
sequence of short *views* (a text, a diagram, a video, an activity) that an engine either serves from an authored lesson
file or generates on the fly. We ask where, view by view, learners leave a lesson, and how well that can be predicted
early enough to act on. We frame it as a discrete-time hazard problem on a person-period table (one row per view), compare
six hazard models under learner-grouped and temporal validation, attribute what drives the prediction to feature
families, and then split "leaving" into pausing (the learner comes back), abandoning and completing. The main finding is in
the title: most non-completed sitting ends are pauses, not dropout, and abandonment is much more predictable than pausing.

This repository contains **code and paper sources only. It contains no data** (see [Data](#data-requirements)).

The three extension packages added by the course team (text features, return vs abandonment, psychology of leaving)
are listed, with how to rerun each, in [Extension packages 1-3](#extension-packages-1-3-how-to-reproduce).

## Research questions

- **RQ1 (prediction).** How well can the end of a sitting be predicted at each view, and does the answer depend on the
  model family (position-only life table, logistic hazard, grouped-time proportional hazards, gradient-boosted hazard,
  random-forest hazard, GRU sequence model) and on the prediction moment (when the view is shown vs when it is left)?
- **RQ2 (drivers).** Which feature families carry the prediction: position, earlier interaction in the sitting, content
  of the view, learner and session context, and (only at exit) the current view's own interaction? Do early views
  (1 to 3) and later views differ?
- **RQ3 (leave types).** Is a sitting end abandonment, a pause followed by a return, or a completion? How are the three
  distributed, how fast do learners return, and can abandonment and pausing be predicted separately?

## Background and key related work

- Weekly MOOC dropout prediction from clickstream counts: Kloft et al. 2014
  ([doi:10.3115/v1/W14-4111](https://doi.org/10.3115/v1/W14-4111)); temporal and stacked models: Fei and Yeung 2015
  ([doi:10.1109/ICDMW.2015.174](https://doi.org/10.1109/ICDMW.2015.174)), Xing et al. 2016
  ([doi:10.1016/j.chb.2015.12.007](https://doi.org/10.1016/j.chb.2015.12.007)); deep and context-rich models: Whitehill et
  al. 2017 ([arXiv:1702.06404](https://arxiv.org/abs/1702.06404)), Feng et al. 2019
  ([doi:10.1609/aaai.v33i01.3301517](https://doi.org/10.1609/aaai.v33i01.3301517)).
- Evaluation methodology for student-success models (temporal or cross-cohort tests change the headline): Gardner and
  Brooks 2018 ([doi:10.18608/jla.2018.52.7](https://doi.org/10.18608/jla.2018.52.7)); review:
  Gardner and Brooks 2018 ([doi:10.1007/s11257-018-9203-z](https://doi.org/10.1007/s11257-018-9203-z)).
- Disengagement has several forms: Kizilcec et al. 2013
  ([doi:10.1145/2460296.2460330](https://doi.org/10.1145/2460296.2460330)); completion as a property of the audience:
  Reich and Ruipérez-Valiente 2019 ([doi:10.1126/science.aav7958](https://doi.org/10.1126/science.aav7958)).
- Discrete-time survival analysis: Singer and Willett 1993
  ([doi:10.3102/10769986018002155](https://doi.org/10.3102/10769986018002155)), Tutz and Schmid 2016
  ([doi:10.1007/978-3-319-28158-2](https://doi.org/10.1007/978-3-319-28158-2)); grouped-time PH: Prentice and Gloeckler
  1978 ([doi:10.2307/2529588](https://doi.org/10.2307/2529588)); competing risks: Prentice et al. 1978
  ([doi:10.2307/2530374](https://doi.org/10.2307/2530374)).
- Leakage: Kaufman et al. 2012 ([doi:10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)); calibration:
  Van Calster et al. 2019 ([doi:10.1186/s12916-019-1466-7](https://doi.org/10.1186/s12916-019-1466-7)); permutation
  importance: Fisher et al. 2019 ([arXiv:1801.01489](https://arxiv.org/abs/1801.01489)); SHAP: Lundberg and Lee 2017
  ([arXiv:1705.07874](https://arxiv.org/abs/1705.07874)).

The full verified list is in `paper/references.bib` and `paper/refs-verified.md`.

## Data requirements

### Data access via the research share

External collaborators get the data as the **Ariadne research share**, a de-identified package of the clean data layer with the same folder layout and file names:

1. Request access to the research share under the research NDA (level A: no learner free text; level B: with learner free text). Keep it only in the storage agreed in the NDA; no re-identification attempts and no verbatim learner quotes in papers. Read its `DATA_CARD.md` for what is included and filtered.
2. Set `DATA_DIR` to the package folder (the one that contains `DATA_CARD.md`, `prod/` and `posthog/`), for example in `analysis/.env`.
3. Run `python analysis/scripts/make_subdata.py` to write this study's working tables to `WORK_DIR`/`OUT_DIR`; the rest of the pipeline runs unchanged.

Works with level A or B (no learner free text is read). `make_subdata.py --all` also runs the three sensitivity builds of `run.sh`.

**The data is NOT in this repository.** It is pseudonymous learner telemetry and production records from the
platform (learner, session and organisation identifiers replaced by salted hashes or tokens; coarse context only). It is
available only to authorised team members, on the project machine, under the team's working rules for learner data. Do
not copy it, or anything derived from it at row level (person-period tables, predictions, SHAP arrays, logs that print
rows), off that machine, into this repository, into issues, or into any external service.

The pipeline reads a *clean data layer* whose root you pass as `DATA_DIR`. The files and columns it reads:

| File (under `DATA_DIR`) | Columns read | Used for |
|---|---|---|
| `posthog/events/chunk_exited.csv` | `event, ts, attempt, lesson, template, ci, task, attempt_no, engaged_ms, wall_ms, busy_ms, lesson_class, learner_known, learner_id` | one row per view exit; the spine of the person-period table |
| `posthog/events/finish.csv` | `ts, attempt, pending, is_correct, completion_pct` | submissions, correctness, video share at finish |
| `posthog/events/attempts.csv` | `ts, attempt, event` (`attempt, activity_graded, activity_retried, answer_changed, skip`) | tries, grades, retries, answer changes, skips |
| `posthog/events/video.csv` | `ts, attempt, event, completion_pct` | video starts, max watched share, media, seeks |
| `posthog/events/tutor.csv` | `ts, attempt, event` (`question_asked, pulse_check_answered, character_summoned`) | tutor use |
| `posthog/events/roleplay.csv` | `ts, attempt, event` (`roleplay_turn`) | role-play turns |
| `posthog/events/lesson.csv` | `ts, learner_id, lesson, event` (`lesson_completed`) | completion label of a sitting end |
| `posthog/learners.csv` | `learner_id, account_class, device, country` | context features, exclusions |
| `posthog/person_lesson.csv` | `learner_id, lesson, source` | read but **not used as a feature** (leaks the outcome, see below) |
| `prod/lesson_attempts.csv` | `attempt, curriculum, ended_reason, attempt_number` | shared attempt id join; validation of the completion label |
| `prod/generations.csv` | `generation, lesson, subsection, curriculum` | content join |
| `prod/rounds.csv` | `round, generation, order, premade, created_at` | content join (one round = one delivered view) |
| `prod/activities.jsonl` | `round, modality, chunk` (item as shown), `engagement[].submitted_at / skipped / modality_engagement.dwell_ms` | modality, item length, number of options; dwell agreement check |
| `prod/templates.csv` | `lesson, language, lesson_type` | lesson-level content features |

Schema notes needed to read the code:

- `attempt` is a lesson-attempt id shared by telemetry and production; an attempt can stay open for weeks.
- `ci` is the position of the view within its subsection (resets per subsection); in production it equals `order` of
  the round, which is how a view is joined to the round, generation and activity that produced it.
- `lesson_class` values used by the code include `public_catalogue`, `public_sample`, `customer_org`,
  `personal_generated`/`user_generated`, `research_study` and `unknown`; `account_class` includes `guest_or_anonymous`,
  `public`, `organisation_account`, `education_account` and `research_participant`.
- Time stamps are ISO 8601 UTC.

Counts of the committed run on the research share (exact attempt-id join; from `analysis/output/stats.json` and
`paper/macros.tex`): 33,618 raw view exits, 24,517 with an attempt id (1,899 attempts, 699 learners). After exclusions
(69 rows of unknown learners, 3,446 rows of research participants, 2,024 rows of research-study lessons, 387 rows
without a lesson label, 1,155 rows of 37 attempts the production cleaning deleted) the sample is **17,436 views, 1,580
sittings, 1,604 attempts, 535 learners, 146 lessons, 24 August to 14 October 2026**. These are the numbers of the
paper, of packages 1-3 and of the course report. (An earlier run on the full internal data had 18,755 views and 1,677
sittings; the research share is the de-identified subset that external collaborators receive.)

## Definitions

- **View**: one `chunk_exited` row; discrete time is the view number `k` within a sitting.
- **Sitting**: a run of views of one learner on one lesson (any attempt) with no gap longer than 30 minutes
  (sensitivity: 10 and 60). Attempts are not sittings: they can span weeks, and an immediate restart opens a new attempt.
- **Hazard outcome**: `end = 1` at the last view of a sitting. Ends within 30 minutes of the export end are censored.
- **Leave types** of a sitting end: *completed* (a `lesson_completed` event of the same learner and lesson between the
  sitting start minus 1 minute and its last view plus 30 minutes); *paused* (not completed, and the learner views the
  same lesson again later, in any attempt); *abandoned* (neither, with at least 14 days of follow-up; sensitivity 7);
  *censored* (neither, less follow-up; excluded from leave-type models).
- **Prediction moments**: *display* (primary), when view `k` is shown: position, content of view `k`, context and the
  interaction of views 1 to k-1. *Exit* (upper bound), when view `k` is left: additionally the current view's own
  interaction. The exit moment is partly detection, because the last record of a sitting is shaped by the act of leaving.

## Setup

Python 3.13 (3.11+ should work). From the repository root:

```bash
python3 -m venv analysis/.venv
analysis/.venv/bin/pip install -r analysis/requirements.txt   # pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, torch, shap
cp analysis/.env.example analysis/.env                         # then set DATA_DIR
```

Environment variables (all paths are resolved in `analysis/scripts/config.py`):

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `DATA_DIR` | yes | none | root of the clean data layer (folder containing `prod/` and `posthog/`) |
| `WORK_DIR` | no | `analysis/data` | row-level intermediates (person-period tables, sittings, predictions, SHAP arrays); git-ignored, keep on the project machine |
| `OUT_DIR` | no | `analysis/output` | aggregate JSON summaries, logs, `stats.json` |
| `PAPER_DIR` | no | `paper` | where `figures/` and `macros.tex` are written |
| `PY`, `TECTONIC` | no | `analysis/.venv/bin/python`, `tectonic` | interpreter and LaTeX engine for `run.sh` |
| `NBOOT` | no | 1000 | bootstrap resamples (200 for a quick run) |

`run.sh` needs no API keys or other secrets and calls no language model. The one exception is optional and outside
`run.sh`: `semantic_analysis/embeddings.py --backend azure` (package 1, item meaning) sends the learner-visible item texts to the
group's Azure OpenAI embedding endpoint in Switzerland, which the research NDA allows (confirmed 28 Nov 2026). It needs
`AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` in `analysis/.env` (see `.env.example`; never commit the key). The
vectors are cached in `DATA`, so the endpoint is called once; the `e5` and `tfidf` backends run locally. `run.sh` creates the venv itself
if `PY` does not exist. The PDF step needs [Tectonic](https://tectonic-typesetting.github.io/) (it fetches `acmart`).

## How to run

```bash
bash analysis/run.sh            # full pipeline + PDF, about 45-60 minutes on a laptop
bash analysis/run.sh --no-pdf   # analysis only
NBOOT=200 bash analysis/run.sh --no-pdf   # quicker bootstrap
```

Single steps (set the variables first, e.g. `set -a; . analysis/.env; set +a`):

```bash
analysis/.venv/bin/python analysis/scripts/00_build.py                    # main build
GAP_MIN=10 TAG=_g10 analysis/.venv/bin/python analysis/scripts/00_build.py  # gap sensitivity build
MODE=display analysis/.venv/bin/python analysis/scripts/10_models.py      # MODE=display|exit, TARGET=end|abandon|pause
```

Outputs: row-level tables in `WORK_DIR`; aggregate JSON and logs in `OUT_DIR`; figures in `paper/figures/`;
`paper/macros.tex` (every number printed in the paper); `analysis/output/stats.json` (all macros plus the aggregate
summaries); `paper/main.pdf` (not tracked). `run.sh` uses `OMP_NUM_THREADS=1` and parallelises over folds with joblib.

## Pipeline

| Script | Purpose | Inputs | Outputs |
|---|---|---|---|
| `common.py` | paths (`DATA_DIR` or `N3_DATA_DIR`), feature families, design matrix, folds, temporal split, metrics | env | |
| `00_build.py` | person-period table: exclusions, event linking, sittings, leave types, lagged features, exact content join | `DATA_DIR` files above; env `GAP_MIN`, `FOLLOW_D`, `TAG` | `WORK_DIR/pp{TAG}.csv.gz`, `WORK_DIR/sittings{TAG}.csv.gz`, `OUT_DIR/build{TAG}.json` |
| `10_models.py` | M0 to M4 under 5-fold learner-grouped CV and the temporal split | `pp*.csv.gz`; env `MODE`, `TARGET`, `TAG`, `NJOBS` | `WORK_DIR/pred_cv_*.csv.gz`, `WORK_DIR/pred_temporal_end_*.csv.gz`, `OUT_DIR/temporal_split_*.json` |
| `11_gru.py` | M5 GRU sequence model, same folds and split | `pp.csv.gz`, prediction files | adds column `M5` to the prediction files |
| `20_eval.py` | AUC (overall, horizons, early/late), Brier, IBS, log loss, calibration, learner bootstrap | prediction files | `OUT_DIR/eval_rq1_*.json`, `OUT_DIR/eval_{abandon,pause}_display.json` |
| `30_drivers.py` | family permutation importance, ablations, SHAP, matched-content sensitivity | `pp.csv.gz` | `OUT_DIR/drivers_rq2_*.json`, `OUT_DIR/shap_importance_*.csv`, `WORK_DIR/shap_*.npy` |
| `35_text.py` | item-text features (learner-visible text scalars, fold-internal TF-IDF/SVD, shuffled control) and their RQ2 ablation; texts read from `DATA_DIR/prod/activities.jsonl` at analysis time | `pp.csv.gz` | `OUT_DIR/text_rq2.json` |
| `40_rq3.py` | leave-type shares, return delays, validation against production outcomes, return-vs-abandon classifier | `pp.csv.gz`, `sittings.csv.gz`, `DATA_DIR/prod/lesson_attempts.csv` | `OUT_DIR/rq3.json` |
| `45_decision.py` | decision view of the abandonment model: precision/recall at flag rates, lift, net benefit; Figure 6 | predictions | `OUT_DIR/decision.json`, `paper/figures/decision.pdf` |
| `47_review_checks.py` | tables added for the 26 Oct review response (fixed follow-up window, match mechanism, clustered intervals) from cached outputs | cached outputs | `OUT_DIR/review_checks.json` |
| `50_sens.py` | gap (10/60 min) and follow-up (7 days) sensitivity | predictions, build JSONs | `OUT_DIR/sensitivity.json` |
| `55_figures.py` | the five vector figures | eval and driver JSONs, `pp.csv.gz`, `sittings.csv.gz` | `paper/figures/*.pdf`, `OUT_DIR/figure_ranges.json` |
| `60_macros.py` | every printed number as a LaTeX macro; `stats.json` | all JSONs, `pp.csv.gz` | `paper/macros.tex`, `OUT_DIR/stats.json` |
| `check_macros.py` | regeneration identical, all used macros defined, no hand-typed digits in the text | `paper/` | exit status |

## Extension packages 1-3: how to reproduce

Three packages extend the pipeline above. Each was planned in `analysis/plan.md` before its models were fitted, and
each writes aggregate results only (no rows, ids or text), which are committed. Every number in the course report can
therefore be checked against a file in this repository without the data; rerunning needs the data (see
[Data access via the research share](#data-access-via-the-research-share)).

| Package | Question | Code | Detailed README | Results |
|---|---|---|---|---|
| 1, text features | Does what the item says, or what the learner typed, improve the drop-off and return models? | `analysis/semantic_analysis/` (`embeddings.py`, `llm_ratings.py`, notebooks `p1_*` to `p1e_*`) | `analysis/semantic_analysis/README.md`; plan.md "Package 1" to "1c" | `analysis/semantic_analysis/results/*.json`; report tables built by `paper/course/make_p1_tables.py` |
| 2, return vs abandonment | Can a logit with 11 features chosen from theory match the gradient-boosting return model? | `analysis/scripts/71_*.py` to `75_*.py`, `79_wp2_figure.py`, `wp2_common.py` | `README2.md` | `analysis/output/wp2_compare.json`, `wp2_effects.json`, `wp2_checks.json` |
| 3, psychology of leaving | Do momentum, fatigue and error signals, and a choice model of stopping, explain where learners leave? Which learners stop easily (mixed and latent class logit), and can they be spotted early? | `analysis/scripts/` 36-39, 41-44, 46, 48, 49, 51-54, `55_wp2_bridge.py`, 56 and `57_rf_reference.py` (the numbers in between belong to the base pipeline), `momentum.py`, `answer_history.py`, `learner_profile.py` | `NOTES.md` (WP3 sections); plan.md E0 to E20 | `analysis/output/` files ending `_e4` to `_e20` plus `momentum_checks.json`, `analysis/output/wp3_summary.md`, `paper/figures/wp3_*.pdf` |

**Order.** Set up as in [Setup](#setup), then from the repository root:

1. **Base pipeline and package 3:** `bash analysis/run.sh --no-pdf`. Package 3's steps (E4 to E15) are part of
   `run.sh`; `42_lockbox.py` is deliberately not (it evaluates the E12 lockbox once). E15 (`51_prev_answer.py`) uses
   package 1's answer embeddings: `run.sh` first runs `semantic_analysis/export_answer_emb.py`, which writes them,
   one row per typed answer, to `analysis/data/answer_emb/` (git-ignored; set `ANSWER_EMB_DIR` for another folder).
   It reads package 1's cache and never calls the API; without that cache `run.sh` skips E15 and keeps its committed
   result. The nested logit in E5 (`37_choice.py`) is cross-checked with
   Biogeme if it is installed (in `analysis/requirements-extra.txt`); the reported estimate does not need it. E16 to E19
   (`52_segments.py` to `55_wp2_bridge.py`) are also in `run.sh`; `55_wp2_bridge.py` runs `71_wp2_features.py` first.
2. **Package 2:** the six scripts in order (`71_wp2_features` first, it builds the table the others use), as in
   `README2.md`. A few minutes; `73_wp2_compare.py` should print AUC .708 for the baseline and .730 for the logit.
3. **Package 1:** follow `analysis/semantic_analysis/README.md`. Encoding the texts calls an Azure OpenAI embedding
   endpoint and the ratings call Gemini on Vertex AI (keys in `analysis/.env`, never committed); both are cached, so
   the notebooks rerun offline in a few minutes each. `p1d` and `p1e` need package 2's `71_wp2_features.py` first.
   The notebooks need Jupyter or an editor kernel (in `analysis/requirements-extra.txt`).
4. **Tests:** `analysis/.venv/bin/pip install -r analysis/requirements-extra.txt` (pytest, Jupyter, Biogeme), then
   `analysis/.venv/bin/python -m pytest analysis/tests -q` (16 tests on
   synthetic tables, no project data).

5. **Course report:** `python paper/course/make_report_macros.py` and `python paper/course/make_p3_appendix.py` (package 3 appendices; both also run at the end of `run.sh`), then
   from `paper/course/`: `tectonic report.tex` (or `latexmk -pdf report.tex`). The macros are copied from the run on
   the research share, so the report always describes the data the three packages ran on.

External models used: Azure OpenAI `text-embedding-3-small` and Google `gemini-4-neon` / `gemini-3.5-flash` (package 1),
both described with their settings in the report appendix; Python libraries are pinned in `analysis/requirements.txt`; optional extras (tests, notebooks, Biogeme) are in
`analysis/requirements-extra.txt`.

## Methods

**Models** (all output the hazard of view `k` on the same person-period rows):
M0 position-only life table; M1 L2-regularised logistic hazard with position dummies; M2 grouped-time proportional
hazards (Prentice-Gloeckler, complementary log-log GLM with position strata, light ridge), the discrete-time Cox form;
M3 gradient-boosted hazard (HistGradientBoosting, 300 trees, 15 leaves, learning rate .05, min leaf 40, l2 1); M4
random-forest hazard (300 trees, min leaf 20); M5 GRU (linear layer, one GRU layer of 32 units, masked BCE, Adam 1e-3,
weight decay 1e-4, early stopping on a learner-grouped inner split, patience 6). Stochastic models average three seeds.
Hyper-parameters were fixed before evaluation (no tuning loop).

**Feature families** (89 columns at display, 113 at exit; defined in `common.py`): *position* (view number in sitting,
position in subsection, subsections started, revisit, attempt switch, view number in attempt, prior sittings, try
number); *earlier views* (lagged dwell, wall time, generation wait, focus, submissions, correct/wrong/pending, skips,
retries, answer changes, video share, tutor questions, role-play turns; cumulative counts, running accuracy, wrong
streak, elapsed minutes, dwell trend); *content* (logged task type, fine modality from the production join, authored vs
generated, item length, number of options, media, lesson authored share, number of subsections, language, lesson type);
*context* (account class, device, country group, lesson class, hour, weekday); *current view* (exit moment only).

**Evaluation protocol**: 5-fold learner-grouped CV (seed 20271), and a temporal split (train on sittings starting before
the 70% view quantile, 1 October 2026; test on the 399 later sittings of 148 learners, 110 unseen in training).
Primary metric: per-view ROC AUC. Also horizon AUC (ends within 3 or 5 views), Brier, integrated Brier over 1 to 10 views
(constant hazard from view `k`, same rule for all models), log loss, calibration intercept and slope, reliability
curves. 95% intervals and model differences from 1,000 learner-cluster bootstrap resamples. Drivers: grouped permutation
importance on M3 out-of-fold (5 repeats; early = views 1 to 3, late = view 4 on), family-only and leave-one-family-out
refits, SHAP (TreeExplainer) on a full-sample fit for direction. Leave types: cause-specific hazards for abandonment and
pausing, and a sitting-end classifier for return vs abandonment.

## Current status and headline results
**Revised draft after a reviewer pass (26 Oct 2026), not peer reviewed.** The paper builds from `paper/main.tex`
(9 pages including references); every number is a macro in `paper/macros.tex`, and `check_macros.py` passes. Numbers
below come from `paper/macros.tex` / `analysis/output/stats.json`. The review and the point-by-point response are in
`review/`.

- **RQ3 leads the paper:** with a fixed 14-day follow-up window (only 3.1% of returns come later), 38% of classifiable
  sitting ends paused, 36% abandoned, 26% completed; 52% of non-completed ends are followed by a return (median about
  16 h; 90% in a new attempt), and 37% of lesson abandonments are followed by activity on another lesson. Abandonment
  hazard AUC .799 (RF; position only .744) vs pausing .672 (.620). Return vs abandonment at the end: AUC .708.
- **Decision view (new, `45_decision.py`):** abandonment is 3.0% of views; flagging the 10% of views at highest risk
  catches 41% of abandonments at 12% precision (lift 4.1), and net benefit stays above "flag all" at every threshold.
  The paper frames this as enough for cheap adaptations, not interruptions.
- **RQ1, display moment, learner-grouped CV (AUC):** random forest .761, gradient-boosted .754, GRU .741, logistic .708,
  grouped-time PH .698, position only .645; temporal split .758 / .758 / .742 / .702 / .689 / .664. RF and GB do not
  differ reliably; GB beats logistic; the GRU is no better than GB in CV and worse on the temporal split. The linear
  baselines are main-effects models, so part of the tree margin may be feature engineering (stated as a caveat).
  Calibration: linear models over-confident (slope .58 to .69), trees near 1 (RF 1.26, too cautious).
- **Exit moment:** scoring when the view is left adds +.030 AUC for GB (.784; RF .783).
- **RQ2:** permutation AUC loss at display: position .105, content .069, earlier views .047, context .005. Earlier views
  matter more in views 1 to 3; content from view 4 on. **Item text (new, `35_text.py`):** learner-visible text scalars
  and a fold-internal TF-IDF/SVD embedding (shuffled control) add nothing measurable beyond length and modality
  (text family permutation loss .015; +text AUC within ±.005).
- **Label validation:** the completion label agrees with production attempt outcomes on 94% of 955 closed attempts
  (recall 96%, precision 90%). Content match status is explained in the paper (unmatched views are non-round screens
  and first views; end views 86% vs 93% matched in the window).

See `NOTES.md` for the analysis log, deviations from the plan, judgement calls and the full claims check.

## Leakage lessons

1. **Enrolment source.** `person_lesson.source` is filled by completion events, i.e. the future. It was the top SHAP
   feature in an early run (GB AUC .80) and was dropped. It is still read in `00_build.py` but never enters a family.
2. **Exit-time features at the last view.** The last logged view of a sitting is produced by the leave (no submission,
   long wall time). Hence the display moment is primary and all history features are lagged to views 1 to k-1.
3. **Match status as outcome proxy.** A submission-time content match fails exactly at sitting ends (no submission),
   so "matched" leaked the outcome. Superseded by the exact attempt-id join; the `matched` flag is not a feature, and a
   matched-only refit is reported.
4. **Restarts as returns.** Attempt-level sittings counted immediate restarts as returns; sittings are therefore defined
   per learner x lesson across attempts.
5. **Tab visibility** exists only as session totals (future information) and is not used.

Rule of thumb for new features: a feature for view `k` at the display moment may only use events with time stamps before
view `k` was shown, and nothing from a table filled after the fact.

## Repository layout
```
.
├── README.md
├── README2.md              package 2 (return vs abandonment): scripts and how to run them
├── SPEC.md                 original one-paragraph project spec
├── NOTES.md                analysis log, deviations, judgement calls, claims check
├── review/                 AIED-style review of the 26 Oct draft and the point-by-point response
├── analysis/
│   ├── .env.example        configuration template (copy to .env)
│   ├── plan.md             analysis plan written before any model was fitted
│   ├── requirements.txt    pinned Python dependencies
│   ├── requirements-extra.txt  optional: pytest, Jupyter, Biogeme
│   ├── run.sh              end-to-end pipeline
│   ├── output/             stats.json and the per-step aggregate JSON of the final run (no rows, ids or text)
│   ├── scripts/            common.py, 00_build.py ... 60_macros.py, check_macros.py; packages 2 (71-75, 79) and 3
│   ├── semantic_analysis/  package 1: embeddings.py, llm_ratings.py, notebooks p1-p1e, results/, slides/, README.md
│   └── tests/              unit tests on synthetic tables (no project data)
├── paper/
│   ├── main.tex, macros.tex, references.bib, refs-verified.md
│   ├── sections/           abstract, introduction, background, method, results, discussion, conclusion
│   ├── figures/            vector PDFs of the paper and of the course report (wp2_*, wp3_*)
│   └── course/             CS-433 course report: report.tex, report_macros.tex (generated), make_report_macros.py,
│                           report_refs.bib; package 1 parts p1_*.tex and make_p1_tables.py
└── report_wp2/             package 2 stand-alone report sources
```

## Reproducibility rules

- Every number in the paper is a macro written by `60_macros.py`; never type a number into `paper/sections/`. Run
  `check_macros.py` after any change.
- Fixed seeds (folds 20271, three model seeds), `PYTHONHASHSEED=0`, pinned requirements. The analysis plan
  (`analysis/plan.md`) is frozen; record any deviation in `NOTES.md` with its reason.
- Hyper-parameters are fixed a priori; if you tune, tune inside the training folds only and report it.
- Learner-grouped splits only: no learner may appear in both training and test.
- Report non-significant differences as "no evidence of", not as "no difference".
- Never commit data or row-level derivatives; `.gitignore` blocks the usual formats, but check `git status` before
  every commit. Only aggregate outputs (like `stats.json`) may be committed.

## Limitations and open questions
- One platform, seven weeks after a telemetry fix, 535 learners; leave-type models rest on 476 learners and have
  wide intervals.
- Item-level content adds little beyond modality and lesson-level content, and item text adds nothing measurable;
  effects of modality or length are observational, not causal.
- The linear baselines are main-effects models; an interaction-aware linear baseline was not fitted (outside the
  pre-registered set; needs a full CV refit).
- No learning outcome is modelled; "completed" is lesson completion.
- Tab-visibility events exist only as session totals; row-level export would add an in-view disengagement signal.
- Open: does an intervention at predicted abandonment (e.g. offering a break or a save point) help? That needs a field
  experiment.

## Good first tasks
1. Reproduce the build on the project machine and diff `OUT_DIR/build.json` against `stats.json["build"]`.
2. Run `run.sh --no-pdf` with `NBOOT=200` and compare AUCs with the headline numbers (CV point estimates should match closely;
   the GRU depends on torch threading).
3. Fit an interaction-aware linear baseline (e.g. logistic with pairwise interactions or splines) under the same folds
   and report it next to M1.
4. Add a proper survival-curve metric (time-dependent concordance) next to the constant-hazard IBS.
5. Try a learned sequence model with attention or a transformer as M6, under the same folds and temporal split.
6. Add calibration-in-the-large recalibration (e.g. isotonic within training folds) for M1/M2 and report the change.

## Anonymity for double-blind review

The paper is anonymous (`acmart` `review,anonymous`). "Ariadne" is a pseudonym for the platform. Do not add the platform
name, customer or organisation names, people's names, lesson codes, places or e-mail addresses to the paper sources,
figures, or this repository, and do not link this repository from the submission. Run an anonymity grep over the paper
sources and the built PDF before any submission.

These two rules (no link, no e-mail addresses) apply to the double-blind Learning @ Scale paper only. The CS-433
course report is not anonymous: it gives the authors' names and EPFL e-mails and links the final commit of this
repository, as the course requires. It still never names the platform operator, its customers or any learner; the
platform is "Ariadne" there too.

## License

All rights reserved; internal research code, do not redistribute.
