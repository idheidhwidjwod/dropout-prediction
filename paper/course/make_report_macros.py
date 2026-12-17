"""Write paper/course/report_macros.tex: every number of the joint course report (packages 1-3).

Reads aggregate result files only (no rows, ids or text):
  WP3 (package 3)  analysis/output/*.json written by scripts 45-55
  WP2 (package 2)  analysis/output/wp2_compare.json, wp2_effects.json (scripts 71-79)
  WP1 (package 1)  analysis/semantic_analysis/results/*.json (notebooks p1-p1e)
A file missing from the working tree is read from origin/main with `git show`, so the macros
can be rebuilt from any branch of the repository.

Usage, from the repository root:  python paper/course/make_report_macros.py
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "course" / "report_macros.tex"
P1 = "analysis/semantic_analysis/results/"
P1E = "p1e_llm_ratings_gemini-4-neon_f30a252d4d.json"
P1R = "llm_ratings_report_gemini-4-neon_f30a252d4d.json"


def load(rel: str) -> dict:
    """Read a JSON result file from the working tree, else from origin/main."""
    path = ROOT / rel
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    txt = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=ROOT, check=True,
                         capture_output=True, text=True, encoding="utf-8").stdout
    return json.loads(txt)


def a3(x: float) -> str:
    """AUC-style number without the leading zero: 0.7537 -> .754."""
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0") else s


def s3(x: float) -> str:
    """Signed difference for math mode: +.010, -.004 (rounds -0.0004 to .000)."""
    if abs(x) < 0.0005:
        return ".000"
    return ("+" if x > 0 else "-") + a3(abs(x))


def ci(d: dict) -> str:
    """Difference with 95% interval, e.g. $+.010$\\,[$+.004$, $+.016$]."""
    return f"${s3(d['d'])}$\\,[${s3(d['lo'])}$, ${s3(d['hi'])}$]"


def ci3(t) -> str:
    return f"{a3(t[0])} [{a3(t[1])}, {a3(t[2])}]"


def pc(x: float) -> str:
    return f"{round(100 * x)}\\%"


def f2(x: float) -> str:
    """Two decimals, without the leading zero below 1 (house style: .88, 3.74)."""
    s = f"{x:.2f}"
    return s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s


def sg2(x: float) -> str:
    """Signed, two decimals, no leading zero: +.30, -.05."""
    return ("+" if x >= 0 else "-") + f2(abs(x))


def orci(t) -> str:
    return f"{f2(t[0])} [{f2(t[1])}, {f2(t[2])}]"


def num(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


M: dict[str, str] = {}

# ---------------------------------------------------------------- package 3 (WP3)
O = "analysis/output/"
ev = load(O + "eval_rq1_display.json")["cv"]
for k, name in [("M0", "Zero"), ("M1", "One"), ("M2", "Two"), ("M3", "Three"), ("M4", "Four"), ("M5", "Five")]:
    M[f"ladM{name}"] = f"{a3(ev[k]['auc'])} [{a3(ev[k]['auc_lo'])}, {a3(ev[k]['auc_hi'])}]"
e4 = load(O + "momentum_e4.json")
M["nSignals"] = str(e4["n_momentum_features"])
M["nMechanisms"] = str(len(e4["mechanisms"]))
M["sigAuc"] = a3(e4["auc"]["M3_mom"]["auc"])
M["sigGain"] = ci(e4["diff"]["M3_mom_vs_base"])
M["sigGainRF"] = ci(e4["diff"]["M4_mom_vs_base"])
M["sigGainLate"] = ci(e4["diff"]["M3_mom_vs_base_late"])
M["sigGainEarly"] = ci(e4["diff"]["M3_mom_vs_base_early"])
tu = load(O + "tuning_e6.json")
M["nSettings"] = str(len(tu["settings"]))
M["tuneGain"] = ci(tu["cv"]["diff"])
best = tu["temporal"]["setting"]
M["tunedSetting"] = (f"learning rate {str(best['learning_rate']).lstrip('0')}, {best['max_iter']} iterations, "
                     f"{best['max_leaf_nodes']} leaves, at least {best['min_samples_leaf']} rows per leaf, "
                     f"L2 penalty {best['l2_regularization']:g}, {round(100 * best['max_features'])}\\% of features per split")
fn = load(O + "final_e8_e9_e11.json")
M["finalAuc"] = a3(fn["E8"]["cv"]["auc_improved"])
M["finalGain"] = ci(fn["E8"]["cv"]["diff"])
M["finalTempAuc"] = a3(fn["E8"]["temporal"]["auc_improved"])
M["finalTempBase"] = a3(fn["E8"]["temporal"]["auc_paper_M3"])
M["finalTempGain"] = ci(fn["E8"]["temporal"]["diff"])
e14 = load(O + "answer_history_e14.json")
M["ansHistGain"] = ci(e14["cv"]["a_ah_vs_improved"])
e15 = load(O + "prev_answer_e15.json")
M["prevAnsGain"] = ci(e15["cv"]["pa_vs_improved"])
e5 = load(O + "choice_e5.json")
M["nsOR"] = f2(math.exp(e5["coef_raw"]["new_section|STOP"]["est"]))
M["choiceRows"] = num(e5["n_rows"])
M["choiceLearners"] = num(e5["n_learners"])
mx = load(O + "mixed_logit_e10.json")
M["mixOR"] = f2(mx["odds_ratio_stop_plus1sd_vs_minus1sd"])
M["mixSigma"] = f2(mx["sigma_asc_stop"][0])
M["mixDraws"] = str(mx["draws"])
M["mixLR"] = f"{mx['lr_stat']:.1f}"
sg = load(O + "segments_e16.json")
noL = sg["mixed"]["plus_traits_without_sitting_length"]
M["traitShare"] = pc(noL["share_of_variance_explained"])
M["orGradedSD"] = f2(math.exp(noL["coef_stop"]["L_accuracy_known"][0]))
M["orAccSD"] = f2(math.exp(noL["coef_stop"]["L_accuracy"][0]))
M["silTwo"] = f2(sg["silhouette"]["2"])
lc = load(O + "latent_class_e17.json")
A, B = lc["classes"][0], lc["classes"][1]
M["lcCert"] = f2(lc["certainty_mean_max_posterior"])
M["lcN"] = num(lc["n_learners"])
M["lcAshare"], M["lcBshare"] = pc(A["share_pi"]), pc(B["share_pi"])
M["lcAp"], M["lcBp"] = pc(A["mean_p_stop_per_view_if_all_in_class"]), pc(B["mean_p_stop_per_view_if_all_in_class"])
M["lcBor"] = orci(B["or_stop_constant_vs_largest"])
M["lcBorPoint"] = f2(B["or_stop_constant_vs_largest"][0])
M["lcAns"], M["lcBns"] = orci(A["or_new_section"]), orci(B["or_new_section"])
M["lcAcomp"], M["lcBcomp"] = pc(A["profile"]["share_completed"]), pc(B["profile"]["share_completed"])
M["lcAaban"], M["lcBaban"] = pc(A["profile"]["share_abandoned"]), pc(B["profile"]["share_abandoned"])
cc = load(O + "course_checks_e18.json")
bc = cc["by_class"]
M["lcAtyped"], M["lcBtyped"] = pc(bc["low_stop"]["share_sittings_with_typed_answer"]), pc(bc["high_stop"]["share_sittings_with_typed_answer"])
M["lcAret"], M["lcBret"] = pc(bc["low_stop"]["return_rate_after_noncompleted"]), pc(bc["high_stop"]["return_rate_after_noncompleted"])
lcI, lcP = cc["learning_curve"]["improved"], cc["learning_curve"]["paper"]
M["lcurveSmall"], M["lcurveFull"] = a3(lcI["0.1"]["test_mean"]), a3(lcI["1.0"]["test_mean"])
M["lcurveSmallN"], M["lcurveFullN"] = str(round(lcI["0.1"]["n_learners_mean"])), str(round(lcI["1.0"]["n_learners_mean"]))
M["lcurveTrainSmall"], M["lcurveTrainFull"] = a3(lcI["0.1"]["train_mean"]), a3(lcI["1.0"]["train_mean"])
M["lcurvePaperSmall"], M["lcurvePaperFull"] = a3(lcP["0.1"]["test_mean"]), a3(lcP["1.0"]["test_mean"])
M["pcaTwo"] = pc(sum(cc["pca"]["explained_variance_ratio"][:2]))
ew = cc["early_warning"]
M["ewN"] = num(ew["n_sittings"])
M["ewRate"] = pc(ew["early_quit_rate"])
M["ewProfile"] = ci3(ew["auc"]["profile_logistic"])
M["ewGB"] = ci3(ew["auc"]["improved_gb"])
M["ewGain"] = ci(ew["diff_gb_vs_profile"])
M["ewRecall"] = pc(ew["top20"]["improved_gb"]["recall"])
M["ewPrec"] = pc(ew["top20"]["improved_gb"]["precision"])
M["ewClassB"] = pc(ew["high_stop_class_share"]["all"])
w19 = load(O + "wp2_bridge_e19.json")
wa, wb, wh = w19["a_wp3_to_wp2"], w19["b_wp2_to_wp3"], w19["class_history"]
M["bridgeWhereGain"] = ci(wa["auc_diff"])
M["bridgeMidOR"] = f2(wa["coef_where"]["middleness"]["odds_ratio"])
M["bridgeMidP"] = a3(wa["coef_where"]["middleness"]["p"])
M["bridgeNsOR"] = f2(wa["coef_where"]["new_section"]["odds_ratio"])
M["bridgeNsP"] = f"{wa['coef_where']['new_section']['p']:.2f}"[1:]
M["bridgeHistGB"] = ci(wb["diff_gb_history_vs_gb"])
M["bridgeHistProfile"] = ci(wb["diff_profile_history_vs_profile"])
M["lcAfirst"], M["lcBfirst"] = pc(wh["low_stop"]["first_sitting"]), pc(wh["high_stop"]["first_sitting"])
M["lcAtrial"], M["lcBtrial"] = pc(wh["low_stop"]["trial_lesson"]), pc(wh["high_stop"]["trial_lesson"])

# ---------------------------------------------------------------- package 2 (WP2)
cmp_ = load(O + "wp2_compare.json")
rows = {r["model | features"]: r for r in cmp_["cv"]}
M["wpTwoN"], M["wpTwoLearners"] = num(cmp_["n"]), num(cmp_["n_learners"])
for key, name in [("gb | current", "Base"), ("logit | ours", "Logit"), ("ridge | ours", "Ridge"),
                  ("gb | ours", "GBours"), ("gb | both", "GBboth")]:
    r = rows[key]
    M[f"wpTwo{name}Auc"] = f"{a3(r['AUC'])} [{a3(r['CI low'])}, {a3(r['CI high'])}]"
    M[f"wpTwo{name}Slope"] = f2(r["calib slope"])
lo, hi = cmp_["cv_diff_ci"]["logit | ours - gb | current"]
M["wpTwoLogitGain"] = ci({"d": rows["logit | ours"]["diff vs ref"], "lo": lo, "hi": hi})
sl = cmp_["calib_slope_ci"]
M["wpTwoLogitSlopeCI"] = f"[{f2(sl['logit | ours'][0])}, {f2(sl['logit | ours'][1])}]"
M["wpTwoBaseSlopeCI"] = f"[{f2(sl['gb | current'][0])}, {f2(sl['gb | current'][1])}]"
sd = cmp_["calib_slope_diff_ci"]["logit | ours - gb | current"]
slope_gain = rows["logit | ours"]["calib slope"] - rows["gb | current"]["calib slope"]
M["wpTwoSlopeGain"] = f"${sg2(slope_gain)}$\\,[${sg2(sd[0])}$, ${sg2(sd[1])}$]"
tmp = {r["index"]: r for r in cmp_["temporal"]["auc"]}
M["wpTwoTempLogit"], M["wpTwoTempBase"] = a3(tmp["logit | ours"]["AUC"]), a3(tmp["gb | current"]["AUC"])
M["wpTwoTempTrain"], M["wpTwoTempTest"] = num(cmp_["temporal"]["n_train"]), num(cmp_["temporal"]["n_test"])
eff = {e["feature"]: e for e in load(O + "wp2_effects.json")["effects"]}
for feat, name in [("frequency", "Freq"), ("guest", "Guest"), ("first_sitting", "First"),
                   ("trial_lesson", "Trial"), ("no_answer", "NoAns"), ("length", "Len"), ("ended_on_error", "Err")]:
    e = eff[feat]
    v = e["effect (points)"]
    M[f"eff{name}Pts"] = str(round(abs(v)))
    M[f"eff{name}"] = f"${'+' if v > 0 else '-'}{abs(v):.1f}$\\,[${e['CI low']:+.1f}$, ${e['CI high']:+.1f}$]"
# appendix: full comparison table (all models and feature sets, CV and temporal split)
tci = {r["index"]: r for r in cmp_["temporal"]["auc"]}
for key, name in [("gb | current", "Base"), ("ridge | current", "RidgeCur"), ("logit | ours", "Logit"),
                  ("ridge | ours", "Ridge"), ("gb | ours", "GBours"), ("ridge | both", "RidgeBoth"),
                  ("gb | both", "GBboth")]:
    r = rows[key]
    M[f"wpTwoTab{name}Auc"] = f"{a3(r['AUC'])} [{a3(r['CI low'])}, {a3(r['CI high'])}]"
    M[f"wpTwoTab{name}Brier"] = a3(r["Brier"])
    M[f"wpTwoTab{name}Slope"] = f2(r["calib slope"])
    M[f"wpTwoTab{name}Temp"] = f"{a3(tci[key]['AUC'])} [{a3(tci[key]['CI low'])}, {a3(tci[key]['CI high'])}]"
    if key != "gb | current":
        lo, hi = cmp_["cv_diff_ci"][f"{key} - gb | current"]
        M[f"wpTwoTab{name}Diff"] = ci({"d": r["diff vs ref"], "lo": lo, "hi": hi})
lo, hi = cmp_["cv_diff_ci"]["logit | ours - gb | ours"]
M["wpTwoLogitVsGBours"] = ci({"d": rows["logit | ours"]["AUC"] - rows["gb | ours"]["AUC"], "lo": lo, "hi": hi})
M["wpTwoTempCut"] = f"{int(cmp_['temporal']['cut'][8:10])} September 2026"
assert cmp_["temporal"]["cut"][5:7] == "09", "temporal cut is no longer in September: update wpTwoTempCut"
M["wpTwoTempN"] = num(cmp_["temporal"]["n_train"] + cmp_["temporal"]["n_test"])
M["wpTwoFollow"] = str(cmp_["temporal"]["follow_up_days"])
# appendix: block tests (full logit against the logit without one block), and the body sentence on blocks
blk = {b["model"]: b for b in load(O + "wp2_checks.json")["blocks"]}
for key, name in [("full", "Full"), ("without history", "NoHist"), ("without session", "NoSit"),
                  ("without context", "NoCtx")]:
    b = blk[key]
    M[f"wpTwoBlk{name}Auc"] = a3(b["CV AUC"])
    M[f"wpTwoBlk{name}Aic"] = f"{b['AIC']:.1f}"
    M[f"wpTwoBlk{name}K"] = str(b["K"])
    if key != "full":
        M[f"wpTwoBlk{name}Df"] = str(int(b["df"]))
        M[f"wpTwoBlk{name}LR"] = f"{b['LR']:.1f}"
        M[f"wpTwoBlk{name}Wald"] = f"{b['clustered Wald']:.1f}"
        M[f"wpTwoBlk{name}P"] = f"$<10^{{{math.ceil(math.log10(max(b['p (LR)'], b['p (Wald)'])))}}}$"
# appendix: all eleven probability effects
for e in load(O + "wp2_effects.json")["effects"]:
    name = "".join(w.capitalize() for w in e["feature"].split("_"))
    M[f"effTab{name}N"] = num(e["n rows"])
    M[f"effTab{name}"] = f"${e['effect (points)']:+.1f}$"
    M[f"effTab{name}CI"] = f"[${e['CI low']:+.1f}$, ${e['CI high']:+.1f}$]"

# ---------------------------------------------------------------- package 1 (WP1)
p1 = load(P1 + "p1_item_meaning_azure.json")
p1b = load(P1 + "p1b_answer_meaning_answers_azure.json")
p1c = load(P1 + "p1c_next3_azure.json")
p1d = load(P1 + "p1d_return_azure.json")
p1e = load(P1 + P1E)
rep = load(P1 + P1R)
cnt = p1b["counts"]
M["pOneItems"], M["pOneItemViews"] = num(p1["counts"]["unique_texts"]), num(p1e["counts"]["item_views"])
M["pOneTyped"], M["pOneTypedEnds"] = num(cnt["typed_views"]), num(cnt["typed_view_ends"])
M["pOneTestViews"], M["pOneTestEnds"] = num(cnt["test_views"]), num(cnt["test_ends"])
M["pOneRetText"] = pc(p1d["counts"]["return_rate_with_text"])
M["pOneRetNoText"] = pc(p1d["counts"]["return_rate_without_text"])
M["pOneOofAuc"] = f2(p1d["oof_text_score_auc_typed"])
M["pOneKept"], M["pOneRated"] = str(len(p1e["kept"])), str(len(rep["ratings"]))
M["pOneUnitsAns"], M["pOneUnitsItem"] = num(rep["units"]["answers"]), num(rep["units"]["items"])
# Gemini annotation relevant to privacy: share of typed answers that mention life outside the course
outside = rep["ratings"]["mentions_outside_life"]["most_common_share"]
M["pOneOutsideLife"] = f"{100 * (1 - outside):.1f}\\%"
fb = p1b["final_test"]
M["pOneRFeffort"] = ci(fb["RF"]["answer meaning + effort"]["vs base"])
M["pOneRFeffortShuf"] = f"${s3(fb['RF']['answer meaning + effort']['shuffled vs base']['d'])}$"
fc = p1c["final_test"]
M["pOneNextShuf"] = f"${s3(fc['GB']['answer meaning']['shuffled vs base']['d'])}$"
M["pOneBaseDisp"] = a3(p1["final_test"]["GB"]["auc_base"])
M["pOneBaseExit"] = a3(fb["GB"]["auc_base"])
M["pOneBaseNext"] = a3(fc["GB"]["auc_base"])
M["pOneBaseRet"] = a3(p1d["cv"]["GB"]["auc_base"])
hz, rc = p1e["hazard"], p1e["return_cv"]
tab = [  # (name, GB difference, second-model difference)
    ("ItemEmb", p1["final_test"]["GB"]["final - base"], p1["final_test"]["RF"]["final - base"]),
    ("ItemLLM", hz["GB"]["question (G)"]["vs base"], hz["RF"]["question (G)"]["vs base"]),
    ("AnsEmb", fb["GB"]["answer meaning"]["vs base"], fb["RF"]["answer meaning"]["vs base"]),
    ("AnsLLM", hz["GB"]["answers (A-F)"]["vs base"], hz["RF"]["answers (A-F)"]["vs base"]),
    ("Flags", fb["GB"]["flags (typed / submitted)"]["vs base"], fb["RF"]["flags (typed / submitted)"]["vs base"]),
    ("NextEmb", fc["GB"]["answer meaning"]["vs base"], fc["RF"]["answer meaning"]["vs base"]),
    ("RetEmb", p1d["cv"]["GB"]["meaning"]["vs base"], p1d["cv"]["logit"]["meaning"]["vs base"]),
    ("RetLLM", rc["GB"]["answers (A-F)"]["vs base"], rc["logit"]["answers (A-F)"]["vs base"]),
]
for name, g, s in tab:
    M[f"tOne{name}GB"], M[f"tOne{name}Two"] = ci(g), ci(s)

# ---------------------------------------------------------------- base numbers of the pipeline
# Copied from paper/macros.tex as written by analysis/scripts/60_macros.py in the SAME run (run.sh calls this script
# right after it), so the course report always describes the data the packages ran on (the research share).
BASE = ["nViews", "nSittings", "nLearners", "nLessons", "dateFirst", "dateLast", "aucDispRF", "aucDispPos",
        "pctNonCompReturn", "seedFold", "cutDate", "temporalQ", "nTrainSit", "nTestSit", "gapMin", "decRfTenRecall"]
paper_macros = (ROOT / "paper" / "macros.tex").read_text(encoding="utf-8")
for name in BASE:
    hit = [l for l in paper_macros.splitlines() if l.startswith(f"\\newcommand{{\\{name}}}")]
    assert len(hit) == 1, name
    M[name] = hit[0][len(f"\\newcommand{{\\{name}}}{{"):-1]
assert M["nViews"] == num(p1["counts"]["views"]), "paper macros and package 1 describe different data"

# subgroup AUC of the final hazard model (E11), used in the ethics section
e11 = fn["E11"]
for key, name in [("account_class=guest_or_anonymous", "Guest"), ("account_class=organisation_account", "Org")]:
    M[f"subAuc{name}"] = ci3(e11[key]["improved"])
    M[f"subEnds{name}"] = num(e11[key]["n_ends"])

# E20: final model against the strongest baseline (RF, M4)
e20 = load(O + "rf_reference_e20.json")
assert abs(e20["cv"]["auc_final"] - fn["E8"]["cv"]["auc_improved"]) < 1e-9, "E20 does not reproduce E8"
M["finalGainRF"] = ci(e20["cv"]["final_vs_M4"])
M["finalTempGainRF"] = ci(e20["temporal"]["final_vs_M4"])
M["rfVsGB"] = ci(e20["cv"]["M4_vs_M3"])

lines = ["% Generated by paper/course/make_report_macros.py from aggregate result files. Do not edit by hand."]
for k in sorted(M):
    assert k.isalpha(), k
    lines.append(f"\\newcommand{{\\{k}}}{{{M[k]}}}")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(M)} macros to {OUT.relative_to(ROOT)}")
