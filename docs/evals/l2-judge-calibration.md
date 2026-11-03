# L2 judge calibration — protocol (P03.M04.S01.T03)

L2 is the existing claim verifier (`basilisk.verification.verify`), not a
new prompt. Calibration measures how often its verdict agrees with a
labelled sample. It is an auxiliary metric, never a certificate and never a
replacement for the deterministic gates.

## Sample

`evals/fixtures/judge_labels.json`:

- one claim per row, tied to the recorded answer (`entry_id`,
  `segment_index`, `entry_prompt_sha256`) and pinned by `claim_sha256` and the
  carried-evidence `used_sha256`;
- the exact carried passages come from the fixture's `used_ids` (no new
  retrieval);
- labels: `supported`, `unsupported`, `ambiguous`;
- the file records `status`, `human_reviewed` and `labels_authored_by`.

The owner delegated label review, so the committed sample now records
`status: reviewed`, `human_reviewed: true` and `reviewed_by`. Review alone
does not enable L2; the judge must also pass the calibration gate below.

## Judge mapping

| Verifier status | Label |
|---|---|
| `supported` | supported |
| `contradicted` | unsupported |
| `insufficient` | ambiguous |
| anything else | error (excluded from agreement) |

A multi-sentence claim is `supported` only if every segment is supported;
any contradiction makes it `unsupported`; otherwise it is `ambiguous`.

## Decision rule

L2 may be described as an auxiliary metric only when all of these hold:

- `status: reviewed` and exact `human_reviewed: true`;
- coverage 1.0;
- sample adequacy: ≥50 labels and ≥5 per class, **or** agreement at least
  the majority-class baseline + 0.10;
- agreement ≥ 0.85;
- Cohen's kappa ≥ 0.6;
- macro recall ≥ 0.75;
- unsupported recall ≥ 0.5 and ambiguous recall ≥ 0.5.

Raw agreement alone is not enough: with 21/27 supported, a trivial
"always supported" judge already scores 0.778. The provider is not
bit-deterministic; the committed report is one measured run, not a
certificate. The report stores the
prompt version, model, agreement, Cohen's kappa, a confusion matrix,
per-class precision/recall and every error. It always sets
`replaces_deterministic_gates: false`.

## Run (paid)

```bash
uv run python evals/judge_calibration.py --provider gemini --delay 5 \
  --report docs/reports/l2-calibration.json
```

No provider call in CI; the committed report is replayed evidence.
