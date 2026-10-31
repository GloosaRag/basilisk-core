# Contextual enrichment qualification — P03.M03.S02.T02

2026-10-31. **Keep production disabled.** Separate generated retrieval context
improves total PASS but regresses three existing comparison metrics. It remains
an isolated experiment, with no serving pointer or production enable switch.
[Numeric evidence](contextual-shadow.json).

## Hypothesis and implementation

The killed breadcrumbs experiment assigned headings from layout proximity,
sometimes attached the wrong spell name, and compressed similarity margins.
This experiment generates a short topic from each raw chunk alone: no nearby
heading, neighbour passage, section-prefix heuristic or cross-source context.
It tests a new ranking signal without changing canonical chunk text or citations.
It does not claim to solve those historical failure modes by assumption.

`basilisk.enrichment` stores the result in `generated_retrieval_context` with
explicit prompt version, model/revision, source signature, privacy declaration
and measured input/output tokens. The signature binds ID/raw text/full metadata,
including workspace/notebook/version/locator/access epoch. Stale, partial or
unsupported records fall back to raw input. The generated text is untrusted
ranking data; it is never authoritative book text.

The experiment encodes generated+raw text with the existing e5-small. Its BM25
seam changes only tokenizer input for the already filtered pool; IDs, raw text
and metadata returned by the actual shared RRF/pipeline remain canonical.
Every actual golden hit is checked against original raw text/full metadata.
`citation_row` strips the generated field before constructing the serving view;
unit tests also inspect the real answer prompt. No production importer wires
the field into indexing, BM25 or generation. The shadow is private context rows
and vectors, not an activatable `index/meta.json` profile.

## Actual local experiment

Pinned [google/flan-t5-small](https://huggingface.co/google/flan-t5-small),
revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, public safetensors
307,867,048bytes. Offline local CPU generation after that one public weight
download; no remote code, hosted inference or document upload. M1Max32GiB,
two CPU threads. Prompt `contextual-v1` is retained verbatim in the module.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python evals/contextual_shadow.py \
  --source-data /path/to/primary-data --output /private/new-context-experiment
```

Final runner refuses existing output, output inside source/repository, local
model aliases that would bypass the Hub revision and private notebook rows.
The actual run output was outside the repository and no alias existed; those
two final path guards were added after inference and tested separately.
Private directory0700, context/vector/report files0600. No raw/generated
passages, copyrighted books, vectors or credentials enter committed evidence.

| Metric | Baseline | Context shadow |
|---|---:|---:|
| PASS / FAIL / SKIP |25 /14 /2|27 /12 /2|
| Mean recall |0.59596|0.67761|
| EN recall |0.80159|0.91468|
| UK recall |0.76768|0.86869|
| Relative metric directions |—|SAME31 / BETTER7 / REGRESSION3|

All2643 source chunks generated context:128.974s generation,43.380s E5
re-encode,482,990 input and16,069 output tokens, zero truncated inputs,
zero empty/invalid fallbacks. Generation excludes initial model loading.
No hosted cost; local compute is not an infrastructure pricing estimate.

New PASS cases are g023/g038. Regressions: g005 first relevant rank2->4,
g018 rank1->2, and g036 recall12/12->7/12. All three still pass their current
verdict threshold; the metric regressions are retained and block enabling.
This prevents aggregate PASS gains from hiding loss of evidence completeness.
RU stays8FAIL/1SKIP because the handbook is absent; no RU-quality claim.

The report retains single-pass timings for transparency, but baseline precedes
the candidate and warms translation/model caches. Those p95 numbers do not
establish latency improvement, serving SLO or target capacity. The model is a
small local experimental generator; no equivalence to a stronger hosted model
or proof of generated factual accuracy is claimed.

## Limits and disposition

Defaults cap3000 chunks,512 input tokens/chunk,48 new output tokens/chunk,
batch8 and900s elapsed generation budget. Maximum allowed chunks5000/deadline
1800s; model.generate has a30s cooperative batch max_time. These are offline
experiment bounds, not hard termination of an untrusted worker. Cancellation/
generation errors abort before any serving state exists; invalid text uses
the raw input. Partial private artifacts can remain for operator inspection.

Original pointer/vectors/chunks/ledger/catalog hashes remain unchanged. Raw
citations and exact metadata passed every actual golden hit check. Golden/
baseline and production retrieval are unchanged. Revisit only with explicit
zero-regression evidence on a representative multilingual corpus and an
agreed offline generation budget. No automatic rollout follows this task.
