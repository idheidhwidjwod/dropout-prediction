#!/usr/bin/env bash
# End-to-end pipeline for N3. Reads only the cleaned research layer (N3_DATA_DIR, default ../../../data/clean; see scripts/common.py).
# Usage: bash analysis/run.sh [--no-pdf]   (about 45-60 minutes on a laptop; NBOOT=200 for a quick run)
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .env ]; then set -a; . ./.env; set +a; fi   # DATA_DIR / N3_DATA_DIR (see .env.example); env vars win
PY="${PY:-$(pwd)/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; PY=$(pwd)/.venv/bin/python
fi
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
S=scripts
echo "[1/9] build person-period table (30-min sittings, 14-day follow-up) + sensitivity builds"
$PY $S/00_build.py > output/build.log
GAP_MIN=10 TAG=_g10 $PY $S/00_build.py > output/build_g10.log
GAP_MIN=60 TAG=_g60 $PY $S/00_build.py > output/build_g60.log
FOLLOW_D=7 TAG=_f7 $PY $S/00_build.py > output/build_f7.log
echo "[2/9] tabular hazard models (display and exit moments)"
MODE=display $PY $S/10_models.py
MODE=exit $PY $S/10_models.py
echo "[3/9] GRU sequence models (both moments in parallel)"
OMP_NUM_THREADS=2 MODE=display $PY $S/11_gru.py > output/gru_display.log 2>&1 &
OMP_NUM_THREADS=2 MODE=exit $PY $S/11_gru.py > output/gru_exit.log 2>&1 &
echo "[4/9] cause-specific hazards and gap sensitivity (tabular)"
NJOBS=3 TARGET=abandon MODE=display $PY $S/10_models.py
NJOBS=3 TARGET=pause MODE=display $PY $S/10_models.py
TAG=_g10 MODE=display $PY $S/10_models.py
TAG=_g60 MODE=display $PY $S/10_models.py
wait
cat output/gru_display.log output/gru_exit.log
echo "[5/9] evaluation"
MODE=display $PY $S/20_eval.py > output/eval_display.log
MODE=exit $PY $S/20_eval.py > output/eval_exit.log
TARGET=abandon MODE=display $PY $S/20_eval.py > output/eval_abandon.log
TARGET=pause MODE=display $PY $S/20_eval.py > output/eval_pause.log
echo "[6/9] drivers (permutation, ablation, SHAP)"
MODE=display $PY $S/30_drivers.py > output/drivers_display.log 2>&1
MODE=exit $PY $S/30_drivers.py > output/drivers_exit.log 2>&1
echo "[7/9] leave types, item-text features, decision view"
$PY $S/40_rq3.py > output/rq3.log
$PY $S/50_sens.py > output/sens.log
MODE=display $PY $S/35_text.py > output/text.log 2>&1
MODE=display $PY $S/36_momentum.py > output/momentum_e4.log 2>&1   # E4 psychological momentum family
$PY $S/37_choice.py > output/choice_e5.log 2>&1                    # E5 nested / sequential logit
MODE=display $PY $S/38_momentum_checks.py > output/momentum_checks.log 2>&1   # E4 robustness (matched views, calibration, horizons)
MODE=display $PY $S/39_tuning.py > output/tuning_e6.log 2>&1                  # E6 nested-CV tuning of M3 (exploratory)
MODE=display $PY $S/41_explore.py > output/explore_e12.log 2>&1               # E12 search on development learners (lockbox excluded)
MODE=display $PY $S/43_temporal_shift.py > output/temporal_shift_e7.log 2>&1  # E7 why the temporal gain vanishes
MODE=display $PY $S/44_final.py > output/final_e8_e9_e11.log 2>&1             # E8 cumulative gain, E9 decision value, E11 subgroups
MODE=display $PY $S/57_rf_reference.py > output/rf_reference_e20.log 2>&1          # E20 final model vs the strongest baseline (RF)
$PY $S/46_mixed_logit.py > output/mixed_logit_e10.log 2>&1                    # E10 panel mixed logit (choice model)
MODE=display $PY $S/48_followups.py > output/followups_e13.log 2>&1           # E13 review follow-ups
MODE=display $PY $S/49_answer_history.py > output/answer_history_e14.log 2>&1 # E14 answer history (from WP1), display time
export ANSWER_EMB_DIR="${ANSWER_EMB_DIR:-$(pwd)/data/answer_emb}"         # E15 input, made from package 1's cached answer embeddings
if $PY semantic_analysis/export_answer_emb.py > output/answer_emb_export.log 2>&1; then
  MODE=display $PY $S/51_prev_answer.py > output/prev_answer_e15.log 2>&1     # E15 previous answer meaning
else echo "  E15 skipped: no cached answer embeddings (see output/answer_emb_export.log); keeping output/prev_answer_e15.json"; fi
$PY $S/52_segments.py > output/segments_e16.log 2>&1                          # E16 learner segments and the x3.7
$PY $S/53_latent_class.py > output/latent_class_e17.log 2>&1                    # E17 latent class logit
MODE=display $PY $S/54_course_checks.py > output/course_checks_e18.log 2>&1    # E18 learning curves, GMM/PCA, early warning
$PY $S/71_wp2_features.py > output/wp2_features.log 2>&1                    # WP2 features (from main), needed by 55
$PY $S/55_wp2_bridge.py > output/wp2_bridge_e19.log 2>&1                      # E19 bridge WP2 <-> WP3
# 42_lockbox.py is NOT part of the pipeline: it evaluates the E12 lockbox once (see plan.md E12)
$PY $S/56_wp3_report.py > output/wp3_report.log                     # package 3 figures and wp3_summary.md
$PY $S/45_decision.py > output/decision.log
$PY $S/47_review_checks.py > output/review_checks.log
echo "[8/9] figures, macros, stats.json, checks"
$PY $S/55_figures.py
$PY $S/60_macros.py
$PY ../paper/course/make_report_macros.py   # numbers of the joint course report (paper/course/report.tex)
$PY ../paper/course/make_p3_appendix.py     # package 3 appendices of the course report (paper/course/p3_appendix.tex)
$PY $S/check_macros.py
if [ "${1:-}" != "--no-pdf" ]; then
  echo "[9/9] PDF"
  cd ../paper && "${TECTONIC:-tectonic}" -X compile main.tex --outdir build > build/tectonic.log 2>&1 || (tail -30 build/tectonic.log; exit 1)
  cp build/main.pdf main.pdf && echo "paper/main.pdf written"
fi
