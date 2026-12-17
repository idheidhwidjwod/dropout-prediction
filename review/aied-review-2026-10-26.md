# AIED 2027 PC review (simulated), 26 Oct 2026

**Paper:** Leaving Is Not Dropping Out: Honest Early Warning for Where Learners Leave a Generated Lesson
**Reviewed artefact:** `paper/main.pdf` built on 26 Oct 2026 after the Phase A additions (9 pages: about 7.3 pages of
body, references from page 8). Read via `pdftotext`. The reviewer role: a PC member who knows the MOOC dropout and
within-session disengagement literature and who will ask what is new beyond "gradient boosting beats logistic" and
whether the actionable claim is earned.

## Summary
The paper models, at the level of single content views, whether a learner's sitting on a generative lesson platform
("Ariadne") ends at the current view. On 18,755 views, 1,677 sittings and 543 learners over seven weeks it benchmarks six
discrete-time hazard models (life table, logistic, grouped-time PH, gradient boosting, random forest, GRU) under
learner-grouped cross-validation and a temporal split, at two prediction moments (when the view is shown; when it is
left). Tree ensembles reach AUC .76 at display time (position only .64); scoring at exit adds about .03, which the
authors attribute partly to detecting the exit itself. Feature-family permutation and ablations put position first,
content second, earlier-view behaviour third and context at zero; the item's wording (new in this version) adds nothing
beyond length and modality. The headline is the label: 54% of non-completed sitting ends are followed by a return to
the same lesson (median 15 h, 90% in a new attempt), so a session-end label mostly measures pauses. Abandonment and
pausing are modelled as separate causes (abandonment AUC .81, pausing .68), and a decision view shows that flagging the
top 10% of views catches 43% of abandonments at 12% precision.

## Relevance to AIED (and to learning at scale)
High. Dropout and disengagement prediction is a core AIED/L@S topic, and generative lesson platforms are a setting the
community has not yet studied at the view level. The leakage framing (display vs exit) and the pause/abandon split
speak to a methodological concern that applies well beyond this platform. The "at scale" claim is modest: 543 learners
and 160 lessons over seven weeks is a production dataset, not a large one, and the paper is honest about that.

## Originality and relation to prior work
What is new: (1) the explicit two-moment evaluation that separates forecasting from detection of the exit; (2) the
empirical demonstration that most session ends are pauses, with a return-delay distribution and a 14-day follow-up rule;
(3) cause-specific hazards for pause vs abandonment; (4) a decision-curve view of what the score buys. The model
comparison itself (six learners, grouped CV, temporal split) is competent but standard; the paper should not let it
lead. The related work now covers weekly MOOC dropout (Kloft, Fei, Xing, Whitehill, Feng, Gardner and Brooks), the
label debate (Kizilcec et al. 2013, Reich and Ruipérez-Valiente 2019), discrete-time survival (Singer and Willett,
Tutz and Schmid, Prentice and Gloeckler), within-session disengagement (Cocea and Weibelzahl 2009; Mills et al. 2014;
Baker et al. 2010), wheel-spinning (Beck and Gong 2013; Botelho et al. 2019), early-warning systems (Arnold and
Pistilli 2012; Jayaprakash et al. 2014), MOOC stopout intervention (Whitehill et al. 2015; Sharkey and Sanders 2014)
and attrition by intent (Kizilcec and Halawa 2015; Moore et al. 2026). All thirteen additions were resolved on Crossref
before being named. Two threads are still thin: (a) "attrition vs pause" at the MOOC level: the paper claims no prior
study separates leaving-then-returning from leaving for good at the view level, which is defensible, but the
MOOC literature on dormant and returning learners (e.g. the "disengaging" vs "auditing" trajectories of Kizilcec et
al. 2013) should be named as the coarse-grained precedent rather than only cited for label choice; (b) survival
analysis of educational time-to-event with time-varying covariates (the person-period logistic form the paper uses)
has been applied to MOOC dropout before; the paper cites the statistical sources but no educational application
besides Moore et al. 2026. Not fatal, but the claim "to our knowledge no published study..." should be scoped to the
view level and to generated content.

## Technical soundness
- **Sitting definition.** A 30-minute gap rule at learner x lesson level, with 10/60-minute sensitivity, and restarts
  within the window continuing the sitting. Reasonable and clearly stated. Censoring of the last 30 minutes before export
  end is handled (zero rows affected).
- **Leakage at display vs exit.** This is the paper's strongest methodological point and is implemented carefully (lagged
  history, no `source`, no tab-hidden totals). One residual channel remains: the content match for the current view is
  made with the round "delivered most recently before the view was left", i.e. using the exit timestamp; and unmatched
  views have a higher hazard (13.4%) while end views are matched less often (83% vs 89%). The matched-only sensitivity
  addresses the consequence but the paper should explain *why* end views are unmatched more often (before the production
  window? last view of a curriculum?) so the reader can judge whether match status is itself a trace of leaving.
- **Learner-grouped and temporal splits.** Good. The temporal split tests 117 unseen learners; fine. Bootstrap CIs are
  learner-clustered on out-of-fold predictions, which does not include refitting variability; the fold range (.739-.775)
  is reported, which is adequate.
- **Calibration.** Slopes are reported but called "acceptable" for the random forest at 1.27, which is under-confident;
  the reliability figure omits the random forest. Say what the slopes mean rather than grading them.
- **Pause vs abandon labels and the 14-day follow-up.** The abandoned label requires "no later view of the same lesson
  and at least 14 days of follow-up". Two issues. (i) The follow-up is variable (14 to 50 days), so "abandoned" means
  "no return in whatever follow-up remained"; a fixed window (return within 14 days = pause, otherwise abandoned) would
  be cleaner, and the share of returns that occur after 14 days bounds the misclassification. The paper reports 7% of
  returns after one week but not after two. (ii) "Abandoned" is lesson-level: a learner who leaves lesson A and works on
  lesson B the next day is "abandoned" on A. The paper should say so and report how often abandoned sittings are
  followed by activity on another lesson, because the intervention implied (adapt the lesson) differs from the one
  implied by platform attrition.
- **Class imbalance.** Base hazard 8.9% per view; abandonment 2.9%. AUC is the primary metric; the new decision view
  gives precision and recall, which is what is needed. The Brier differences are tiny and should not be over-read.
- **Hyper-parameters fixed in advance.** Stated and credible (plan written before fitting). But fixing a plain L2
  logistic with position dummies and no interactions makes "trees beat linear" partly a statement about feature
  engineering; the discussion says as much ("the signal is a set of interactions") but the results section should not
  present the gap as a property of the model class.
- **Contrast tests (RQ3).** Mann-Whitney and chi-square on 1,088 sitting ends ignore learner clustering (416 learners,
  several sittings each). The p-values are therefore anti-conservative; either cluster the tests or label them
  descriptive.
- **GRU.** On 1,677 short sequences the GRU comparison is under-powered; "not improved on by a GRU" (abstract) is too
  strong for a negative result of this size. "No evidence that" is the house wording and should be used.

## Evaluation and reproducibility
Metrics and splits are complete and the pipeline is described script by script. Every number is a macro. The data are
pseudonymous production telemetry that cannot be released; the paper does not say whether the code will be, nor
whether the de-identified person-period table could be. Add a reproducibility statement.

## Clarity and presentation
Well written, dense. The headline "leaving is not dropping out" is in the title and the last bullet, but the abstract
and the key insights lead with the model benchmark; the paper reads as a horse race with a twist at the end. Lead with
the label finding, then the leakage point, then the benchmark as the means. Figures are clear and colour-blind safe;
Figure 5 (return delay) is typeset before Figures 3 and 4. Table 1 is dense (ten columns, 6-point type) but legible.
Notation: "sitting", "view", "attempt" and "session" are used consistently once defined, but "session" still appears
in the abstract and introduction before "sitting" is introduced. RQ1 reports many numbers that are also in Table 1.

## Ethics and anonymity
Grep of the PDF text for the platform's real name, affiliations, customer and people names, Swiss places, lesson codes
and organisation tokens: no hits (only "role play" and "L@S" false positives). The platform is "Ariadne"; customer
lessons are a share; no learner text is quoted. The ethics paragraph names the right misuse (ranking or reporting
individuals) and the main error mode (most stops are pauses). It should add that the score concentrates on first views
of guests on try-out lessons, so a deployed flag would act disproportionately on anonymous newcomers, and that withholding
or degrading content for "likely leavers" is a misuse.

## Strengths
1. A genuine methodological contribution: the two-moment evaluation and the quantified cost of detection-as-prediction.
2. The label analysis (pause vs abandonment, return delays, new-attempt returns, production-validated completion) is
   careful and changes how session-end labels should be read.
3. Pre-registered-style plan, fixed hyper-parameters, learner-grouped and temporal validation, clustered bootstrap CIs,
   matched-only sensitivity, honest negative result on item text.
4. The decision view turns an AUC into a statement a practitioner can use.

## Weaknesses (most serious first)
1. **The actionable claim is only half earned (Sections 4.3, 5).** Abandonment is "predictable" (AUC .81) but at the
   view level it is rare (2.9%), and the decision view shows that a selective flag is wrong seven times out of eight.
   The paper says this in the new paragraph but the abstract, the key insights and the conclusion still say "abandonment
   is predictable ... early warning should target abandonment" without the qualifier. Fix: carry the precision/recall
   statement into the abstract and the insights, and state what action the score can justify (cheap, silent adaptations).
2. **The abandoned label is lesson-level and uses a variable follow-up (Section 3.3).** Report the share of returns
   after 14 days, run a fixed-window sensitivity, and report how many "abandoned" sittings are followed by activity on
   another lesson. Rename or qualify ("abandoned the lesson") accordingly.
3. **Match status as a trace of leaving (Sections 3.2, 4.2).** End views are matched less often and unmatched views have
   a higher hazard. Explain the mechanism and report the match rate by end status inside the production window.
4. **"Trees beat linear" is presented as a model-class result (Section 4.1).** With a main-effects logistic baseline the
   gap partly measures interactions the trees find. Either add an interaction-aware linear baseline or state the caveat
   where the result is reported, not only in the discussion.
5. **Clustered inference for the RQ3 contrasts (Section 4.3).** Replace or supplement the Mann-Whitney/chi-square
   p-values with learner-clustered intervals.
6. **Negative results stated too strongly (abstract, Section 4.1).** "Not improved on by a GRU", "adds none",
   "adds nothing": use "no evidence of" with the interval, per the paper's own convention elsewhere.
7. **Story order (abstract, Section 1).** Lead with the label finding.
8. **Reproducibility statement missing (Section 3).** Say what will be released.
9. **Ethics (Section 5).** Add the newcomer/guest concentration and the content-withholding misuse.

## Questions for the authors
1. How often does a learner who "abandoned" a lesson appear on another lesson afterwards?
2. What share of returns happen after 14 days, and does a fixed 14-day window change the pause/abandon shares?
3. Why are sitting-end views less often matched to an engine round? Is it the production window, the last round of a
   curriculum, or something that happens at exit?
4. Would a logistic hazard with position-by-family interactions close part of the gap to the trees?
5. Does the first-view hazard (23%) dominate the abandonment model, i.e. is the model mostly identifying "guest, first
   view, try-out lesson"? The 52% first-view share among flagged views suggests so.

## Minor comments (page -> fix)
- p.1 abstract: "sittings" used before definition; add "(runs of views without a long gap)".
- p.1 abstract: "are not improved on by a GRU" -> "no evidence of improvement from a GRU".
- p.1 insights: bullet 3 "add none" -> "add no measurable discrimination (permutation loss .003)".
- p.2 background: scope the "to our knowledge" claim to view-level and generated content.
- p.3 3.3: state that "abandoned" is lesson-level.
- p.4 4.1: "Calibration is acceptable" -> describe slopes (RF under-confident at 1.27).
- p.5 figure order: Figure 5 appears before Figures 3 and 4; move the figure or renumber.
- p.6 4.3: tests ignore clustering; add clustered intervals or say descriptive.
- p.7 5: "A teacher or a platform acting on the score" is the right frame; make the same point in the abstract.
- p.8 conclusion: "only abandonment is predictable in advance" -> add "and only to a degree that justifies cheap actions".
- References: [39] Whitehill et al. 2015 is typeset without a venue (SSRN entry); give the EDM 2015 venue.

## Overall score: 3 (weak accept, borderline) — confidence 4
Justification: the methodological framing (display vs exit; pause vs abandon) is a real contribution and the analysis
is unusually careful, but the paper over-claims actionability in its framing relative to its own decision view, the
abandoned label needs the fixed-window and lesson-level qualifications, and the model benchmark is standard. With the
fixes above (all of which can be made from the existing data) this is a 4.
