# Embedding shadow qualification — P03.M03.S02.T01

2026-10-31. Decision: retain the default multilingual-e5-small. No promotion,
backend pin, package release or production configuration change.
[Numeric evidence](embedding-shadow.json).

## Reproducible protocol

Actual retained SRD corpus: 2643 rows, identical source IDs, texts and full
metadata in both profiles. Current primary pointer, vectors, chunks, ledger
and catalog hashes are checked before/after; the original is read-only.
Candidate: intfloat/multilingual-e5-base, immutable Hub revision
`d128750597153bb5987e10b1c3493a34e5a4502a`, dimension768. The legacy primary
is dimension384 with unknown revision; no revision was retroactively invented.
Model download was public, local inference costs hosted$0, no corpus was sent
to an external embedding service.

Apple M1 Max32GiB, macOS ARM64; explicit CPU inference, torch_threads2.
Separate sequential processes per profile, actual shared golden pipeline,
41 cases, 99 warm raw-query encode samples (33 eligible questions x3).
Same historical document codec (no passage prefix), E5 query prefix, unit
normalization and unchanged 800/120 chunks. Candidate has its own data root,
build/checkpoint/ledger and pinned tokenizer/model; it is never selected by
the primary pointer. The script refuses reports inside either data root.

```bash
uv run python evals/embedding_shadow.py --source-data /path/to/primary-data \
  --report /private/results/primary.json
uv run python evals/embedding_shadow.py --source-data /path/to/primary-data \
  --shadow-data /private/new-shadow-data --model intfloat/multilingual-e5-base \
  --revision d128750597153bb5987e10b1c3493a34e5a4502a \
  --report /private/results/base.json
uv run python scripts/verify_embedding_rollback.py \
  --primary-data /path/to/primary-data --shadow-data /private/new-shadow-data \
  --report /private/results/rollback.json
```

Models must already be cached; the harness is offline-first. Results contain
public case IDs and numbers, never retrieved text. Indexes remain private and
uncommitted. Final-code readback repeats the eval by using each retained
profile as `--source-data`; it does not rebuild or upload books again.

## Observed results

| Metric | e5-small primary | e5-base shadow |
|---|---:|---:|
| PASS / FAIL / SKIP |25 /14 /2|26 /13 /2|
| Mean golden recall |0.59596|0.64310|
| EN recall |0.80159|0.92857|
| UK recall |0.76768|0.74747|
| Warm raw encode p50 / p95 ms |9.62 /10.85|27.71 /33.00|
| Single-pass pipeline p95 ms |253.60|278.90|
| Process RSS after queries, bytes |1,711,833,088|2,806,824,960|
| Vector file bytes |4,059,776|8,119,424|
| Candidate re-encode/build seconds |—|129.95|

g021 becomes PASS; g017 recall improves but verdict remains FAIL. UK g008
recall drops4/9 ->2/9. RU has8FAIL/1SKIP in both profiles because the RU
handbook is absent; this is no RU-quality or zero-gap success claim.

The overall gain is insufficient: a UK regression, 3.04x encode p95, doubled
vector bytes, larger observed process footprint and no agreed target budget.
RSS includes construction/cache/build allocations, not steady-state serving
RAM; constructor may initially auto-select MPS, while every encode explicitly
uses CPU. Pipeline p95 is one small pass with optional stages, not a service
SLO. Final-code readbacks ran alongside other verification and confirm counts/
identity only; their timings are not substituted into this comparison.
Earlier P03.M03.S01.T03 replay timings used the old device selection and must
not be described as a CPU performance baseline.

The [model card](https://huggingface.co/intfloat/multilingual-e5-base) recommends
query/passage prefixes. This experiment deliberately retains the historical
document codec to isolate the model change; optimized passage-prefix training
compatibility is not measured. The installed SentenceTransformer encode API
supports [explicit inference device](https://sbert.net/docs/package_reference/sentence_transformer/model.html).

## Guarded identity and rollback

Manifest identity explicitly binds model, dimension, normalization, tokenizer,
backend, query prefix and optional immutable revision. Declared partial or
contradictory profiles fail closed. An entirely missing legacy profile remains
usable only in unpinned legacy mode. Same-dimension, different-revision models
cannot silently mix. Cache keys include revision; all scoped store views keep
identity. Loader and writer metadata use the same captured configuration.
Deletion preserves the original surviving vector identity and provenance;
full rebuilding across revisions re-encodes retained documents. A Chroma import
with unknown revision cannot claim a new pin.

Actual API qualification starts three fresh processes: primary -> shadow ->
retained primary. Each searches the SRD via RagEngine; wrong model/revision
is rejected, source IDs/full metadata match and both profiles stay unchanged.
Returning to the retained primary requires no re-upload or re-encode. It is a
profile-directory selection with process restart, not cross-model activation
through the same-model snapshot command. No in-flight global data-root hot
swap, HTTP deployment or independent-host cutover is claimed.

Primary golden scoped/all: PASS25 FAIL14 SKIP2 ERROR0, SAME36 BETTER3,
REGRESSION0. Baseline and14 preexisting dataset failures remain unchanged.
