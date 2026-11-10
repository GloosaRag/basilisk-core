# Public API — `basilisk.api`

`basilisk.api` is the **only supported public surface** for the CLI and every
backend. Server code imports `basilisk.api`; closed internal modules
(`basilisk.pipeline`, `basilisk.retrieve`, `basilisk.store`, …) are not an
API contract and may change without notice. `basilisk.api.__all__` is the
source of truth for exported names.

Versioning follows the repository tag: `pyproject.toml` version, the
`vX.Y.Z[-rc.N]` tag and `basilisk.__version__` (installed metadata) must
agree. Pre-releases are tagged on `development`; the server pins a tag and
`uv.lock` records its commit (see `docs/branching.md`).

## Quick start

```bash
uv sync
uv run basilisk models pull
uv run basilisk ingest data/raw/YourBook.pdf --source-id yourbook
uv run basilisk index data/processed/yourbook.jsonl
uv run basilisk ask "How does grapple work?"
```

```python
from basilisk.api import (
    AskRequest, Credentials, ExecutionContext, Ports, RagEngine,
    SearchRequest,
)

engine = RagEngine()
context = ExecutionContext.local()

hits = engine.search(SearchRequest(query="grapple", use_intent=False),
                     context=context)
answer = engine.ask(
    AskRequest(query="How does grapple work?", use_intent=False),
    Credentials.from_env(),          # BYOK; no key is stored in the DTO
    context=context,
)
print([(h.source, h.page) for h in hits.hits])
print(answer.answer, answer.citations)
```

`Credentials.from_env()` reads provider keys from the process environment;
the core never reads `.env` itself (the CLI does). The server passes
per-request BYOK credentials.

## Facade

| Group | Methods |
|---|---|
| Lifecycle | `status()`, `warmup()`, `list_domains()`, `explain_term()` |
| Retrieval | `search()`, `search_decomposed()`, `compare_rulesets()` |
| Generation | `ask()`, `ask_stream()`, `brief()`, `source_summary()` |
| Authority / screening | `resolve_authority()`, `review_screening()` |
| Sources | `prepare_ingest()`, `ingest()`, `delete_document()`, `list_documents()`, `publish_public()`, `prepare_publication()`, `list_public_corpora()`, `revoke_source()`, `prepare_derivative()`, `validate_derivative()`, `lookup_citation()` |
| Planner | `prepare_decomposition()` |

All data methods take a required `ExecutionContext`; there is no implicit
"all sources" default. `Ports` injects optional stages and backend-owned
authorizers. Returned DTOs are frozen Pydantic models; use
`Model.model_json_schema()` for the wire schema.

## DTO catalog

| Area | Public names (`__all__`) |
|---|---|
| Context | `ExecutionContext`, `AuthorizedCorpus`, `ExecutionBudget`, `TraceContext`, `Credentials`, `CancelToken`, `AccessRequest`, `MAX_K` |
| Requests / results | `SearchRequest`, `AskRequest`, `SearchResult`, `AskResult`, `DecomposedSearchResult`, `SubqueryEvidence`, `SubqueryPlan`, `RulesetComparisonRequest`, `RulesetComparisonResult`, `RulesetEvidence`, `ComparedPassage`, `BriefRequest`, `BriefResult`, `SourceSummaryRequest`, `SourceSummaryResult`, `HistoryTurn`, `PlanRequest` |
| Evidence | `Hit`, `Citation`, `CitationLookupRequest`, `EvidenceSpan`, `VerificationResult`, `VerificationUsage`, `ClaimVerdict`, `SourceVersion`, `SourceMetadata`, `SourceLease`, `DocumentInfo`, `IngestRequest`, `IngestStage`, `PublicCorpusInfo`, `PublicCorpusSpec`, `PublicLicense` |
| Authority / screening | `AuthorityRequest`, `AuthorityClaim`, `AuthorityDecision`, `AuthorityResult`, `ScreeningReviewRequest`, `ScreeningReviewHit`, `ScreeningReviewResult`, `ScreeningSignal`, `EvidenceFilter`, `resolve_authority` |
| Domains / rules | `DomainInfo`, `TermInfo`, `RulesetRef`, `RulesetTarget`, `RulesetComparisonResult` |
| Ports | `Ports`, `PassageGate`, `NoOpPassageGate`, `LocalThresholdGate`, `JevPassageGate`, `GateCapabilities`, `GateResult`, `GatePolicy`, `RerankProvider`, `RerankPolicy`, `RerankRequest`, `RerankScores`, `CrossEncoderReranker`, `QueryPlanner`, `DecompositionPolicy`, `DecompositionState` |
| Streaming | `StreamEvent`, `StreamMeta`, `StreamToken`, `StreamStatus`, `StreamCitation`, `StreamVerified`, `StreamDone` |
| Diagnostics | `Status`, `WarmupReport`, `Diagnostics`, `TokenUsage`, `ProviderAttempt` |
| Parsers | `parse_document`, `DocumentFormat`, `ParsedDocument`, `ParsedBlock`, `ParserLimits`, `DocumentParseError`, `ParseLimitError`, `EmptyParseError` |

`DocumentFormat` is `pdf | docx | html | txt | md`. Parser errors are
`ValueError` subclasses with structural reasons; they are not core error
codes. `ParsedDocument` carries exact character offsets, structural locators,
parser version and warnings; pageless documents use line markers such as
`[source, lines.2-4]`.

## Errors

Every facade error derives from `BasiliskError` and carries a stable `code`.
The server maps these codes to HTTP; clients should not parse messages.

| Code | Exception |
|---|---|
| `UNKNOWN_DOMAIN` | `UnknownDomainError` |
| `INDEX_NOT_READY` | `IndexNotReadyError` |
| `RETRIEVAL_ERROR` | `RetrievalError` |
| `DECOMPOSITION_FAILED` / `DECOMPOSITION_STALE` / `DECOMPOSITION_BUSY` | `DecompositionError` and subclasses |
| `PROVIDER_ERROR` / `MISSING_API_KEY` | `ProviderError` / `MissingCredentialsError` |
| `CANCELLED` / `DEADLINE_EXCEEDED` | `CancelledError` / `DeadlineExceededError` |
| `UNSUPPORTED_FORMAT` / `SCANNED_DOCUMENT` / `EMPTY_DOCUMENT` | `UnsupportedDocumentError` / `ScannedDocumentError` / `EmptyDocumentError` |
| `OCR_PAGE_LIMIT` | `OcrBudgetError` |
| `DOCUMENT_NOT_FOUND` | `DocumentNotFoundError` |
| `INGEST_ERROR` | `IngestError` |
| `SCOPE_VIOLATION` / `ACCESS_REVOKED` / `REVIEW_DENIED` | `ScopeError` / `AccessRevokedError` / `ReviewDeniedError` |
| `PUBLIC_CORPUS_CONFLICT` | `PublicCorpusConflictError` |
| `EVIDENCE_POLICY_UNAVAILABLE` | `EvidencePolicyError` |
| `INTERNAL_ERROR` | base `BasiliskError` |

## Compatibility policy

- **Additive only in a compatible release.** New optional DTO fields and new
  exported names are compatible. Removing or renaming a public field, error
  code, method or `StreamEvent` discriminator needs a major version (or an
  explicitly documented deprecation window).
- **Internal modules are closed.** Backends must not import
  `basilisk.pipeline`, `basilisk.retrieve`, `basilisk.store`,
  `basilisk.index` or other internals. Extend through `Ports` or a domain
  adapter; do not fork the pipeline.
- **Server mirror models.** The server keeps its own ports models and a
  contract test compares them with `basilisk.api`; a mismatch is a release
  blocker.
- **OpenAPI.** `/v1` is the server contract. A core release must not change
  `/v1` or recorded client messages without an explicit compatible schema
  and a recorded decision.
- **Pre-releases.** `vX.Y.Z-rc.N` tags live on `development`; production
  releases go through `release/prod-vX.Y.Z → main` (`docs/branching.md`).

## Index migration

The core supports two manifest formats:

- **format 1** — historical Chroma build;
- **format 2** — current exact `vectors.npy` + `chunks.jsonl` build.

A format-2 index is built with `basilisk index …` and switched atomically.
A format-1 index is **not readable** by this core: `status()` may still
report `index_ready=True` because it only reads `meta.json`, but every
retrieval raises `INDEX_NOT_READY`. Convert it once with:

```bash
uv run basilisk index --migrate
```

Migration preserves chunk ids, their order, texts, vectors and row metadata
(source/page/version/ACL fields that the legacy build carried). It does not
carry the legacy `documents` registry or recomputed parser/chunker/embedding
identity, and it does not invent editions, ACLs or revisions. A failed
migration leaves the previous index serving. A source deletion/revocation is durable and cannot be
undone by replaying an older build. For a new embedding profile, build a
separate data root and restart; the primary root is the rollback path.

## Degraded states

The core degrades, but never silently claims success:

| Failure | Behavior |
|---|---|
| Missing index / format-1 legacy build | `IndexNotReadyError`; `status()` reads only `meta.json`, so a legacy build can still show `index_ready=True` until retrieval fails |
| Missing encoder | warmup reports false; retrieval fails as `INDEX_NOT_READY` or `RETRIEVAL_ERROR` |
| Translation model/pair unavailable | raw query is searched; `diagnostics.degraded` records `translate` |
| Intent detector unavailable | factual default; no crash |
| Jev gate unavailable/failed | raw evidence retained; `gate_status` is `failed`/`degraded` |
| Reranker unavailable | original candidate order; `diagnostics.degraded=["rerank"]` |
| Verifier unavailable | `VerificationResult.status="unavailable"`; STRICT does not publish unsupported claims. LOOSE does not verify (`AskResult.verification is None`); `not_run` is a standard/strict answer with no extractable claims |
| No relevant passage | local refusal / honest `Not found`; no provider call |
| Scanned PDF without OCR | `ScannedDocumentError`; never an empty answer |
| OCR budget hit | text pages kept; warnings/`OCR_PAGE_LIMIT` when strict |
| Source guide unavailable | `SourceSummaryResult.status="unavailable"`, no generated body |
| Cancellation/deadline | `CancelledError` / `DeadlineExceededError`; streams close the provider |

`Diagnostics.degraded` and `WarmupReport` are the machine-readable signals;
a `False` warmup field means "fallback at query time", not a crash.

## Settings

All core settings are `BASILISK_*`; relative data roots resolve from the
caller's cwd, then are fixed for the process.

| Variable | Default | Meaning |
|---|---|---|
| `BASILISK_DATA_DIR` | `./data` | index, processed chunks, decision log |
| `BASILISK_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | encoder for indexing and queries |
| `BASILISK_EMBEDDING_REVISION` | unset | immutable 40/64-hex Hub revision; must match the index profile |
| `BASILISK_DOMAIN` | only registered domain | default domain when a command names none |
| `BASILISK_DECISION_LOG` | `1` | CLI decision log under `data/decisions.jsonl` |
| `BASILISK_HF_OFFLINE` | `1` | load models from the local cache only |
| `BASILISK_TRANSLATE_BEAMS` | `1` | MarianMT beams; `0` = model default |
| `BASILISK_TRANSLATE_INT8` | `0` | opt-in int8 (platform-dependent output) |
| `BASILISK_TRANSLATE_BUDGET_MS` | `2000` | translation fan-out budget; `0` = none |
| `BASILISK_TORCH_THREADS` | torch default | CPU threads |
| `BASILISK_INGEST_PROFILE` | `baseline` | `baseline` or `experimental` |
| `BASILISK_ANSWER_CACHE` | `0` | optional ready-answer cache |
| `BASILISK_ANSWER_CACHE_SIZE` | `256` | cache entries |
| `BASILISK_OCR_ENABLED` | `1` | OCR pages without a text layer |
| `BASILISK_OCR_DPI` | `300` | OCR render resolution |
| `BASILISK_OCR_MAX_PIXELS` | `20000000` | per-page render cap |
| `BASILISK_OCR_MAX_PAGES` | `50` | OCR pages per document |
| `BASILISK_OCR_STRICT_BUDGET` | `0` | `1` = refuse the document when the budget is hit |
| `BASILISK_OCR_PAGE_TIMEOUT_S` | `60` | wall-clock cap per OCR page |
| `BASILISK_OCR_CPU_S` | `300` | CPU seconds for the OCR child |
| `BASILISK_OCR_MEMORY_MB` | `2048` | address-space cap for the OCR child |
| `BASILISK_OCR_THREADS` | `1` | onnxruntime intra-op threads |
| `BASILISK_OCR_MODEL_DIR` | unset | offline OCR model dir |

Provider keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `TYPESAFE_API_KEY`) are
BYOK/CLI environment values, not core settings; never log or commit them.

## Examples

`examples/search_smoke.py` and `examples/ask_smoke.py` use fake `Ports`
and a fake provider: **no index, no models, no network, no secrets**. They
are smoke tests for the public facade and are run by
`tests/test_public_api_examples.py`.

```bash
uv run python examples/search_smoke.py
uv run python examples/ask_smoke.py
```
