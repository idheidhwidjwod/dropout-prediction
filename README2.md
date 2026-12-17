# WP2 – Return vs. abandonment after a sitting (theory-driven logit)

This file documents the WP2 extension added on top of the existing pipeline (see `README.md`). It does not modify
any existing script: all WP2 code lives in `analysis/scripts/71_*.py` to `75_*.py`, `79_wp2_figure.py` and
`analysis/scripts/wp2_common.py`.

## Question

When a learner stops a sitting without finishing the lesson, will they come back to that lesson (`paused`, y = 1) or
not (`abandoned`, y = 0)? The paper's baseline for this task is a gradient-boosting classifier on ~110 features
(`40_rq3.py`, AUC .708). WP2 asks whether a **binary logit with 11 features chosen in advance from theory** (learner
history, sitting, context) can match it while staying interpretable.

- Unit: one row per `paused` or `abandoned` sitting end (1,023 rows, 406 learners); completed and censored ends are
  excluded, as in `40_rq3.py`.
- Model: V_abandon = 0, V_return = ASC + Σ β_j x_j, estimated by maximum likelihood (statsmodels `Logit`), with
  learner-clustered standard errors.
- Evaluation: same rows and same 5 learner-grouped folds as `40_rq3.py` (`GroupKFold`, seed 20271); AUC with 95%
  learner-bootstrap CIs (B = 1000), paired AUC differences, Brier score, calibration; plus a temporal split.

## Features

| Block | Feature | Definition | Form |
|---|---|---|---|
| history | `first_sitting` | no earlier sitting by this learner (any lesson) | 0/1 |
| | `recency` | days since the learner's previous sitting stopped | ln(1 + days) |
| | `frequency` | learner's sittings started in the 7 days before this one | ln(1 + n) |
| | `other_lessons` | distinct other lessons in earlier sittings | ln(1 + n) |
| | `returned_before` | an earlier sitting was already followed by a return to its lesson | 0/1 |
| sitting | `length` | views in the sitting | ln(n) |
| | `ended_on_error` | last graded view had a wrong and no correct answer | 0/1 |
| | `success_rate` | correct / graded answers in the sitting (0 if none) | [0, 1] |
| | `no_answer` | no graded answer in the sitting | 0/1 |
| context | `guest` | guest or anonymous account | 0/1 |
| | `trial_lesson` | public sample lesson | 0/1 |

Leakage rule: history features only use sittings that **stopped before the current sitting started**; sitting
features only use the views of the current sitting. `71_wp2_features.py` checks this with assertions.

## How to run

Prerequisites: the main pipeline has been run once (`run.sh`, see `README.md`), so that `analysis/data/pp.csv.gz`
and `analysis/data/sittings.csv.gz` exist. The data are under NDA and are not in the repository. Dependencies are
those of `analysis/requirements.txt` (numpy, pandas, scikit-learn, statsmodels, scipy, matplotlib).

Linux / macOS (from the repository root):
```bash
for s in 71_wp2_features 72_wp2_logit 73_wp2_compare 74_wp2_effects 75_wp2_checks 79_wp2_figure; do
  python analysis/scripts/$s.py || break
done
```

Windows PowerShell (using the project virtual environment):
```powershell
$env:PYTHONUTF8 = "1"
foreach ($s in "71_wp2_features","72_wp2_logit","73_wp2_compare","74_wp2_effects","75_wp2_checks","79_wp2_figure") {
  analysis/.venv/Scripts/python.exe "analysis/scripts/$s.py"; if ($LASTEXITCODE -ne 0) { break }
}
```

Total runtime is a few minutes (mostly bootstraps). The number of bootstrap draws can be lowered for a quick test
with `NBOOT_WP2=100`. Scripts must be run in order: 71 builds the feature table used by all the others.

To check that the run reproduced our results: `73_wp2_compare.py` should print a cross-validated AUC of .708 for the
baseline (gradient boosting on the current features) and .730 for the logit.

## Scripts

| Script | What it does | Output |
|---|---|---|
| `wp2_common.py` | shared helpers: feature list, sitting ends, current features of `40_rq3.py`, temporal split, models, cross-validation, learner bootstrap | – |
| `71_wp2_features.py` | builds the 11 features (one row per sitting end) with leakage assertions | `analysis/data/wp2_features.csv.gz` |
| `72_wp2_logit.py` | null / base / full logit: log-likelihood, ρ², AIC, likelihood-ratio tests, coefficients vs. expected signs, correlations | printed |
| `73_wp2_compare.py` | main comparison: logit vs. ridge and gradient boosting on current / our / both feature sets; CIs, calibration, temporal split | `analysis/output/wp2_compare.json` |
| `74_wp2_effects.py` | probability effects (average marginal effects, in percentage points) with bootstrap CIs | `analysis/output/wp2_effects.json` |
| `75_wp2_checks.py` | joint block tests (history, sitting, context): full model vs. model without the block | `analysis/output/wp2_checks.json` |
| `79_wp2_figure.py` | report figure of the probability effects of 74 (no new computation) | `analysis/output/wp2_effects.pdf`, `.png` |

All scripts print and save aggregates only (no individual rows).

## Design choices worth knowing

- **Same rows and folds as the baseline.** `73_wp2_compare.py` asserts that the folds are identical to those of
  `40_rq3.py`, and prints the AUC of "gb | current", which should be the baseline's .708, so the comparison is fair.
- **Temporal split restricted to sitting ends with 14 days of follow-up.** "Abandoned" requires 14 days without a
  return (`00_build.py`), so recent sitting ends can only be labelled as returns; the pipeline's own temporal cut gives
  a test set with almost no abandonments. We keep the 866 ends with 14 days of follow-up and cut at the 70% quantile of
  their start dates (23 Sep 2026): 606 training and 260 test ends.
