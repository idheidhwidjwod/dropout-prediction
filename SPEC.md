# N3 (L@S 2027, research paper 10 pp acmart).
Working title: Predicting where learners leave a generated lesson: chunk-level early warning from interaction and content.
Data: `clean/posthog/events/` (chunk_exited with dwell, finish with correctness, attempts incl. skips/retries/LLM grades,
video, lesson starts/completions, tutor events), about 2,000 sessions from about 970 learners after the telemetry fix;
session and learner context from `clean/posthog/attempt_summary.csv` and `learners.csv` (account_class, device, country);
content features per lesson/subsection/modality from `clean/prod/` (generations, rounds, activities: modality, item length,
whether the chunk is generated or authored, embedded media) matched on lesson + time where needed (report match rates), and
from the lesson JSONs in `data/content/skills`.
RQs: (1) How well can the end of a session be predicted at each chunk (discrete-time hazard): logistic hazard,
gradient-boosted hazard, random survival forest / Cox, and a sequence model (GRU over the chunk sequence); grouped CV by
learner and a temporal split; AUC per horizon, Brier/IBS, calibration. (2) What drives exits: interaction signals (dwell,
wrong answers, retries, skips, video abandonment, tab hidden) versus content signals (modality, item length, generated vs
authored, position in subsection) versus context (account class, device, lesson type); permutation importance and SHAP;
which signals are early (first three chunks) versus late. (3) Is "leaving" abandonment or completion-on-another-day?
Separate sessions that end and return later (same learner, same lesson) from true abandonment and model both.
Positioning: L2 (an earlier paper draft in ../L2-production-engine) reported a descriptive session-end hazard and weak
clusters on aggregate data; this paper is the predictive, row-level model comparison. Do not reuse L2's tables; cite it
as an anonymised companion if needed.
