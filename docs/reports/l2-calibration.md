# L2 judge calibration — observed (P03.M04.S01.T03)

2026-11-03. Numeric evidence
[l2-calibration.json](l2-calibration.json). Sample:
`evals/fixtures/judge_labels.json` (27 claims: 21 supported, 3 unsupported,
3 ambiguous). Labels are `status: reviewed`, `human_reviewed: true`
(owner delegated the review to the agent).

| | |
|---|---|
| Judge | existing claim verifier, `claim-verifier-v1:cae919a73a` |
| Provider / model | `gemini` / `gemini-3.5-flash-lite` |
| Calls | 27, one per claim, 5s throttle; coverage 1.0 |
| Agreement | **0.852** (23/27 valid predictions) |
| Cohen's kappa | **0.571** |
| Macro recall | **0.556** (supported 1.000, unsupported 0.000, ambiguous 0.667) |
| Majority-class baseline | 0.778 (always "supported") |
| Decision | **REPORT-ONLY** — the stronger gate is not met |

The provider is not bit-deterministic even at temperature 0: earlier runs
of the same/similar samples scored 0.905/0.669, 0.818/0.421, 0.815/0.423
and 0.778/0.357. `L014`, `L020`, `L021`, `L025` and `L027` moved between
runs. This
report is one measured run; the agreement is not a certificate.

## Confusion matrix

| human \ judge | supported | unsupported | ambiguous | error |
|---|---:|---:|---:|---:|
| supported (21) | 21 | 0 | 0 | 0 |
| unsupported (3) | 0 | 0 | 3 | 0 |
| ambiguous (3) | 1 | 0 | 2 | 0 |

Per-class: supported precision/recall 0.955/1.000; unsupported 0.000
recall (n=3); ambiguous precision 0.400, recall 0.667.

## Error analysis

- **L015** (g025, price asserted with no carried passage) judged
  `insufficient`/refused; the human label is `unsupported`.
- **L022** (g008 "total of 4 races") judged `insufficient`/refused; no
  carried count, the golden set expects 9.
- **L025** (g030 teleport/forced movement) judged `supported`; only the
  explosion/gravity half is carried, so the human label is `ambiguous`.
- **L027** (g021 "total of 1 race") judged `insufficient`/refused; the
  carried text says "members of a few races", so the count is unsupported.

The judge **never emits `unsupported`** on this sample: all three
unsupported claims become `ambiguous`. That is the main quality gap. The
sample also has 27 labels, below the 50-label target, and no class has 5
cases (unsupported 3, ambiguous 3).

## Why L2 is still off

The stronger gate requires all of:

- `status: reviewed` and `human_reviewed: true` (now true);
- coverage 1.0 (true);
- sample adequacy: ≥50 labels and ≥5 per class, **or** agreement ≥
  majority baseline + 0.10 (false: 27 labels, 3/3 per minority class,
  0.852 < 0.778 + 0.10);
- agreement ≥ 0.85 (true: 0.852);
- kappa ≥ 0.6 (false: 0.571);
- macro recall ≥ 0.75 (false: 0.556);
- unsupported recall ≥ 0.5 (false: 0.000);
- ambiguous recall ≥ 0.5 (true: 0.667).

This is the correct outcome: human review alone does not make the judge
reliable. L2 remains an auxiliary, report-only measurement.

## Is 0.85 too strict?

No; the problem is that **raw agreement alone is too weak** with an
imbalanced sample. With 21/27 supported, a judge that always says
"supported" already scores 0.778. Lowering the floor to 0.80 would let a
near-trivial judge pass. That is why the gate now pairs 0.85 with kappa,
macro recall, per-class recall and a sample-size/majority-margin check.

## What this does not prove

- No production L2 gate and no replacement of retrieval/citation/access
  checks.
- No RU/2024 coverage in this sample (SRD-only fixture).
