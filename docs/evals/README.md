# Evals methodology

| Artifact | What it is | Task |
|---|---|---|
| `evals/run.py`, `evals/golden_qa.json`, `evals/baseline.json` | $0 retrieval harness and its measured baseline | P03.M04.S01.T01/T02 |
| `evals/answer_baseline.json` | Versioned recorded answers (L1 fixture) | P03.M04.S01.T01 |
| `docs/evals/answer-baseline.md` | L1 replay protocol and update rules | P03.M04.S01.T01 |
| `docs/reports/answer-baseline.{json,md}` | Observed L1 report | P03.M04.S01.T01 |
| `evals/judge_calibration.py`, `docs/evals/l2-judge-calibration.md` | L2 judge calibration (report-only draft sample) | P03.M04.S01.T03 |
| `src/basilisk/shadow_eval.py`, `docs/evals/shadow-evaluation.md` | Privacy-safe shadow policy, artifacts, triage, deletion hook | P03.M04.S01.T04 |

L2 calibration is in `l2-judge-calibration.md` / `docs/reports/l2-calibration.*`;
the privacy-safe shadow policy is in `shadow-evaluation.md`.

The retrieval baseline in `evals/baseline.json` is measured on the CI-open
SRD 5.1 corpus. The answer fixture is measured on the same corpus: the RU
handbook is copyrighted and is not available to CI, so RU entries record
the honest refusal the pipeline gives on that corpus, not RU quality.
