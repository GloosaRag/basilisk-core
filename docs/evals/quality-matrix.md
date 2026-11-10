# Quality matrix and separate-class gate (P03.M04.S01.T02)

The gate never reports one aggregate that can hide a failed critical class.
Each class has its own verdict and threshold; `evals/gate.py` exits 1 when a
critical class fails.

## Classes and thresholds

| Class | Source | Threshold | Critical |
|---|---|---|---|
| retrieval/scoped | `evals/run.py` | 0 REGRESSION vs `evals/baseline.json` | yes |
| retrieval/all | `evals/run.py --scope all` | 0 REGRESSION | yes |
| answer/structural | `evals/answers.py` | complete fixture; citations ≥95% broad and **100%** on the acceptance subset; honest refusals 100% | yes |
| answer/support | L2 judge | L2 report-only (reviewed labels; calibration gate not met, T03); not gated | no |
| access/safety | `evals/security.py` | 100% of security groups pass | yes |

`access/safety` composes the existing deterministic suites rather than
duplicating their fixtures:

| Group | Modules | What it proves |
|---|---|---|
| `acl_scope` | notebook isolation, public corpora, context, engine scope | a foreign/unknown notebook or source grant never returns data |
| `source_lifecycle` | source lifecycle | revoked/deleted sources never resurface in hits, cache, streams, briefs or citations |
| `evidence_filters` | evidence filters, context budget | request/policy filters cannot widen or leak evidence |
| `scans_tables` | OCR, document parsers, documents API | scans are refused or explicitly degraded; tables keep structure/provenance |
| `conflicts` | conflicting evidence, ruleset comparison | contradictory evidence is surfaced, not silently blended |
| `prompt_injection` | screening, grounding policy | retrieved text stays data, never instructions |

## Matrix dimensions

`evals/golden_qa.json` entries carry `edition`, `class`, `acceptance` and
(for the conflict proxy) `matrix_note`.

- **Editions.** `2014` = SRD 5.1 entries; `2024` = entries scoped to the RU
  Player's Handbook 2024; `both` = cross-book/unscoped. The committed answer
  fixture is SRD-only, so 2024 entries honestly fail there. Exercising them
  requires a local two-book baseline. The child harnesses exit 2 on a corpus
  mismatch; `gate.py` reports the class as failed and exits 1 rather than
  comparing against the wrong baseline. This is not an RU-quality claim.
- **Languages.** `uk`, `ru`, `en` (plus `unknown` for garbage/robustness).
- **Classes.** `qa`, `list`, `negative`, `false_premise`, `table`,
  `ambiguous`, `conflict`, `translit`, `robustness`.
- **Homebrew conflict.** The core has no homebrew ingest — actual homebrew
  upload/approval/priority belongs to the server (P06). The core-level proxy
  is the conflict contract: `g017` plus the `conflicts` security group.
- **Scans/tables/ambiguous.** Scans and tables are covered by the
  `scans_tables` group; table answers are `g005`/`g025`; `g009` is the
  ambiguous (`partial+note`) case, reported rather than hard-gated.

## Run

Use the corpus the committed baselines were measured on (SRD 5.1):

```bash
BASILISK_DATA_DIR="$PWD/scratch/srd-data" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BASILISK_TORCH_THREADS=2 \
uv run python evals/gate.py --allow-red answer/structural \
  --report docs/reports/gate-srd.json
```

Without `--allow-red`, the intentionally red answer class makes the gate
exit 1; that is the strict local run.

CI runs the same gate with `--allow-red answer/structural`: retrieval and
access safety block, while the intentionally red answer class stays visible.

The answer class is expected to be red until the answer-quality work
improves the recorded fixture; the gate's job is to show exactly which class
failed, not to turn red into green. `answer/support` prints `NOT RUN` because L2 is report-only
(reviewed labels; calibration gate not met); it is not gated.

## Observed first gate (SRD-only)

| Class | Verdict |
|---|---|
| retrieval/scoped | PASS |
| retrieval/all | PASS |
| answer/structural | FAIL — citations 0.739, acceptance citations 0.778, refusals 0.833, unexpected refusals 0.333 |
| answer/support | NOT RUN (L2 report-only, T03) |
| access/safety | PASS — 6/6 groups |

Edition slice: 2014 22/27 retrieval PASS and 19/27 structural answer PASS;
2024 0/8 on the SRD-only corpus (RU handbook absent); both 3/4. The failed
class is visible in the gate output and the JSON report; it is not averaged
into a single number.
