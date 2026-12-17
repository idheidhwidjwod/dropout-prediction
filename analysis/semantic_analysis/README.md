# Semantic analysis (package 1: what the text says)

Does text help predict where learners stop? Three questions, each tested the same way: develop on sittings before the
70% time cut, lock one version in a file, then test once on later sittings against the paper's hazard models (M3
gradient boosting, M4 random forest), with a shuffled-text control. Design, choice and result of each are in
`analysis/plan.md` (Packages 1, 1b, 1c).

- **p1, item meaning:** does the item text the learner sees improve the display-time models?
- **p1b, answer meaning and effort:** does what the learner typed (and how much, how fast) improve the exit-time models?
- **p1c, quit within the next 3 views:** on views that do not end the sitting, does the typed answer predict that the
  sitting ends within the next 3 views?
- **p1d, return after a stopped sitting:** on Cécile's WP2 task (`README2.md`), does what the learner typed during a
  sitting that stopped early predict whether they come back to the lesson?
- **p1e, LLM ratings:** a Gemini model rates each typed answer on 40 points (emotion, effort, giving up,
  understanding, self-image, form) and each item on 8 (difficulty, reading load, fun…); do these ratings improve the
  drop-off models (as in 1 and 1b) or the return model (as in 1d)?

| File | What it is |
|---|---|
| `embeddings.py` | encodes each unique item text once and caches the vectors in `DATA` (backends: `azure`, `e5`, `tfidf`) |
| `p1_item_meaning.ipynb` | the analysis: develop on sittings before the 70% time cut, then one locked test on later sittings |
| `results/p1_item_meaning_azure.json` | aggregate results of the Azure run (no row-level data) |
| `p1b_answer_meaning.ipynb` | learner-typed answers: meaning, effort (length, time to submit) and typed / submitted flags |
| `results/p1b_answer_meaning_answers_azure.json` | aggregate results of p1b |
| `p1c_next3.ipynb` | same inputs as p1b, new target: the sitting ends within the next 3 views |
| `results/p1c_next3_azure.json` | aggregate results of p1c |
| `p1d_return.ipynb` | WP2's rows, folds and baselines plus per-sitting effort and a text score; needs `scripts/wp2_common.py` |
| `results/p1d_return_azure.json` | aggregate results of p1d |
| `llm_ratings.py` | the frozen 48-rating codebook, the Gemini calls (cached in `DATA`, ratings only), the pilot agreement check and the drop rules |
| `p1e_llm_ratings.ipynb` | tests the ratings by block: drop-off (later sittings) and return (WP2 cross-validation, later period) |
| `results/llm_ratings_report_<model>_<hash>.json` | pilot agreement, distribution and kept list of each rating (no outcomes) |
| `results/p1e_llm_ratings_<model>_<hash>.json` | aggregate results of p1e |
| `export_answer_emb.py` | writes the cached answer embeddings, one row per typed answer, for package 3's E15 (`scripts/51_prev_answer.py`) to `DATA/answer_emb` (git-ignored); `run.sh` calls it |

## Rerun

From `analysis/`, with the venv and `analysis/.env` set up as in the main README:

1. `python semantic_analysis/embeddings.py --check` checks the Azure settings with one dummy call (sends no project data).
2. `python semantic_analysis/embeddings.py --backend azure` encodes the 14,117 item texts (about 1 h at 20k tokens/min;
   resumes if interrupted). Only item texts are sent, to the group's Azure endpoint in Switzerland, as the research NDA
   allows. `--backend e5` or `--backend tfidf` runs locally instead.
   For p1b and p1c, `--text answers` encodes the 2,157 unique learner-typed answers instead (a few minutes). Sending
   learner answers to the same Azure endpoint was approved on 8 Dec 2026.
3. Open `p1_item_meaning.ipynb` (or `p1b_answer_meaning.ipynb`, `p1c_next3.ipynb`, `p1d_return.ipynb`) from this folder and run it top to bottom. Predictions are cached in `DATA`, so a
   rerun takes about 5 minutes (mostly the bootstrap); from scratch, development takes about 15 minutes.

p1d first needs `python scripts/71_wp2_features.py` (writes `DATA/wp2_features.csv.gz`); it has no development
phase (every setting is fixed in advance) and runs in about a minute.

The final choice (§5 of p1, p1b and p1c) is locked in `DATA/p1*_final_lock_<run>.json`: a different `FINAL` is refused unless
`OVERRIDE = True`, which the results then report.

p1e (LLM ratings), from `analysis/`, after `GEMINI_KEY` is in `analysis/.env`:

1. `python semantic_analysis/llm_ratings.py --check` sends a made-up question and answer only, to test the settings.
2. **Data rule:** the commands below send learner answers and item texts to Google (Vertex AI). They refuse to run
   until `GEMINI_DATA_OK=1` is in `analysis/.env`; set it only once the data provider has confirmed in writing that the research
   NDA allows it. Only the texts are sent, never learner IDs. Confirmed on 15 Dec 2026: the data provider allows the project's
   data to be sent to its Gemini endpoint (Vertex AI, in the provider's own Google Cloud project).
3. `python semantic_analysis/llm_ratings.py --pilot` rates 200 answers and 200 items with both models
   (1,600 calls), then `--run` rates everything with the main model (20,654 calls, about 6.5 M input tokens;
   resumes if interrupted), then `--report` applies the drop rules fixed in advance (pilot kappa < 0.40, or one value
   on more than 98% of units) and writes the kept list. No outcome is used in any of these steps.
4. Run `p1e_llm_ratings.ipynb` top to bottom (needs `scripts/71_wp2_features.py` for the return part). It never calls
   Gemini. `FAKE = True` runs it on random ratings to test the plumbing (results go to `DATA`).

## Results

**p1, item meaning.** Chosen version: the embedding reduced to 16 numbers (`emb_K16`). On later sittings: no evidence of improvement
(GB −0.006 [−0.021, +0.009], RF −0.004 [−0.010, +0.002] AUC). Giving the models all 1,536 numbers made them worse,
and a small neural-network text score did no better than a logistic one.

**p1b, learner answers.** A typed answer only exists once the view is over, so p1b compares against the exit-time
baseline; against the display-time one, "no submission" leaks the outcome. Chosen meaning version: `emb_K32`; the
typed / submitted flags were added as a third question because they carried the development gain. On later sittings
(base AUC GB 0.778, RF 0.774): answer meaning +0.001 / +0.002, no evidence. Meaning + effort: RF +0.013
[+0.003, +0.024], but the same model with shuffled text gets nearly all of it (+0.002 vs shuffled), so the gain is
effort, not meaning. Flags: GB +0.006 [−0.004, +0.016], RF +0.008 [+0.002, +0.015], RF only, so no pass under the
"both models" rule. Length and time to submit add nothing beyond the two flags.

**p1c, quit within the next 3 views.** Rows: views that do not end the sitting (15,856; 3,140 positives). Chosen
meaning version: `emb_K32` (best mean development gain, nothing passed in development). On later sittings (base AUC GB
0.636, RF 0.661): no evidence for any question. GB answer meaning +0.011 [+0.001, +0.021], but shuffled text gets
+0.010 of it (+0.002 vs shuffled); RF +0.000. Meaning + effort: GB +0.008, RF +0.002. Flags: GB −0.003, RF +0.004
[+0.001, +0.006], again RF only.

**p1d, return after a stopped sitting.** Rows: WP2's 1,023 `paused` / `abandoned` sitting ends (406 learners); 354
(35%) contain typed text, and those are followed by a return 68% of the time against 45% without. Baselines reproduce
WP2 exactly: Cécile's 11-feature logit (CV AUC 0.730) and gradient boosting on the paper's features plus hers (0.745).
All settings were fixed before any result; cross-validation is the test, WP2's later-period split a confirmation.
No evidence for any question. Effort: logit +0.001 [−0.008, +0.009], GB +0.002 [−0.004, +0.008]. Meaning: logit
+0.004 [−0.003, +0.012], GB −0.002 [−0.009, +0.005]. Meaning + effort: logit +0.003, GB −0.002. The later period
agrees (all intervals contain 0). In the full-sample logit the text blocks are significant (likelihood ratio,
effort p = 0.009, meaning p = 0.0008), but this does not carry over to prediction: the effort signal is mostly
"typed anything" (+0.51 log-odds of returning, p = 0.01, given the 11 features) and longer answers; the meaning
signal rests on a text score whose out-of-fold direction is reversed (AUC 0.44 among ends with typed text, where 0.5
is chance), which the logit then uses with a negative weight. Lesson identity does not explain the reversal (out of
fold, lesson return rates still rank ends at 0.64). We read it as noise from a 1,536-number model fitted on about
280 sittings.

**p1e, LLM ratings.** `gemini-4-neon` rated all 2,179 typed answers (3 calls each) and 14,117 item texts (1 call
each), with no failed units; `gemini-3.5-flash` rated a 200 + 200 pilot to measure agreement. The drop rules fixed in
advance kept 20 of 48 ratings: effort (5), understanding (5), form (3) and the item ratings (7). Emotion, self-image
and giving-up were dropped because learners almost never express them in these exercise answers (one value on more
than 98% of answers), and four more because the two models disagreed (kappa < 0.40). Bases reproduce the paper and
WP2 exactly. No evidence for any block, on either target. Drop-off, later sittings: all ratings GB +0.005
[−0.003, +0.012], RF +0.003 [−0.001, +0.007]; item ratings GB +0.002, RF −0.000. Return, cross-validation: all
ratings logit +0.001 [−0.007, +0.009], GB −0.017 [−0.028, −0.007] (many weak columns hurt boosting on 1,023 rows,
as the random-ratings test also showed); the later period agrees.
