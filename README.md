# Basilisk

Local multilingual **RAG core engine** with domain adaptations on top. The core handles the hard parts once — ingestion, indexing, cross-language retrieval, passage gating, grounded generation — and each domain (tabletop RPGs, medicine, law, docs) plugs in as an adapter: its books, its chunking rules, its grounding policy, its evals.

**Adapter #1 (reference implementation): D&D.** Ask in Ukrainian, Russian, or English — get grounded answers with page sources from English and Russian rulebooks. Runs on CPU, no GPU needed; generation via free cloud LLMs with your own keys (BYOK).

Status: core pipeline working. The web platform (`basilisk-server` + `basilisk-client`) is private for now — see [basilisk-showcase](https://github.com/GloosaRag/basilisk-showcase) for its architecture. Retrieval core is measured with 41 eval queries, a unit regression suite and a zero-regression harness.

## Why a core, not another chatbot

Every domain RAG rebuilds the same plumbing: chunking, embeddings, hybrid search, language mismatch, hallucinating generators. Basilisk builds it once, with two properties most setups lack:

1. **Cross-language retrieval that actually works.** A Ukrainian question against a Russian book («Які підкласи є у жерця?») missed everything with a plain multilingual encoder (measured: 0/4 recall). Query translation fan-out — translate the query into each book's language before embedding, equal candidate split, round-robin merge — brought it to **4/4** with no regressions. Doctrine: *translation is precision, multilingual embeddings are the recall floor.*
2. **Grounded by construction.** Exact (not approximate) vector serving, optional Jev passage gate, temperature-0 generation with `Sources: [book, p.N]`, honest `Not found` instead of invented answers. Fail-safe everywhere: missing model, dead detector, gate error → raw-query path. The system degrades, never crashes.

## How it works

```
PDF -> ingest (clean, chunk 800/120, page-type tags)
  -> index (multilingual-e5-small embeddings -> versioned build, LangMap: book -> language)
  -> retrieve: intent route -> translate query per book language (MarianMT, direct pairs, no pivot)
     -> equal-split vector search + BM25 RRF fusion, round-robin merge
  -> [optional] Jev passage gate (hosted discriminator, --jev)
  -> answer (Gemini / Groq, temperature=0, Sources: [book, p.N])
```

Key decisions (see `ARCHITECTURE.md` for numbers behind each):

- **Exact numpy cosine serving, not ANN.** Chroma HNSW went blind three times (true 0.83-cosine neighbors absent even from top-50). Since 0.4 the index is a versioned snapshot (`vectors.npy` + chunk rows) served from memory: ~2 ms p50 / 5 ms p95 per search at 10k chunks, vs 123 / 155 ms for the old Chroma read at 2.6k. Builds switch atomically; a failed build leaves the previous one serving.
- **One selected vector backend.** The [measured backend comparison](docs/reports/vector-stores-exact.md) retains format2 ExactStore at the current scale ([ADR-0009](docs/adr/0009-vector-backend.md)). Qdrant and pgvector remain isolated candidates; no automatic migration or ANN. Local protected replay and multiprocess recovery are verified in P03.M03.S01.T03; independent-host/deployment qualification remains separate.
- **Embedding profiles.** Manifest model/dimension/tokenizer/normalization and
  optional `BASILISK_EMBEDDING_REVISION` bind indexing and queries. Wrong or
  partial declared profiles fail closed; legacy unpinned indexes remain
  supported. The [CPU shadow comparison](docs/reports/embedding-shadow.md)
  retains e5-small. Use a separate data root and restart for a new profile;
  retain the primary root for rollback without another upload. Do not change
  global data roots while requests/writers are active.
- **Contextual enrichment stays experimental.** Separate versioned generated
  context improved aggregate retrieval but caused three metric regressions;
  [qualification](docs/reports/contextual-shadow.md) keeps it disabled.
  Raw citation text and answer context remain the source's original text.
- **Versioned source guides.** `RagEngine.source_summary` returns a generated
  navigation aid with original-source references, or explicit unavailability.
  Current read scope/version/permissions also guard cached results. A guide
  never replaces retrieved evidence; [contract and limits](docs/source-summary.md).
- **Exact adapter contracts.** The selected format2 backend keeps one existing upsert/delete writer and shared BM25/RRF path. Its internal scoped `count` agrees with dense/lexical filters; nested result metadata is copied so callers cannot mutate cached index/citation facts. No new HTTP endpoint or store is introduced.
- **Explicit protected index recovery.** Local `index --checkpoint/--replay-build/--activate-build` preserve the live-pointer schema and add verified sidecars, retained checkpoints and current-ledger checks. Replay stages before a same-corpus atomic switch; [recovery runbook](docs/runbooks/index-recovery.md). Legacy behavior remains compatible until adoption.
- **Translation fan-out, width-invariant.** Per-language `k` splits sum to the same width, so the Jev gate never sees more candidates regardless of language count. Jev and the answer prompt always get the raw query.
- **Versioned domain vocabulary.** The standard translator protects known
  term names around MT; lexical queries keep the original plus canonical
  aliases. `RagEngine.explain_term(term, domain=...)` returns public labels
  and source references. `list_domains()` reports `glossary_version`.
  The D&D seed covers Fireball, Delayed Blast Fireball, advantage and grapple
  in uk/ru/en; RU/UK labels are search aliases, not official translations.
- **Explicit source authority.** `RagEngine.resolve_authority(request,
  context=...)` resolves confirmed evidence within one edition, scope and
  target rule. A trusted `Ports.authority_provider` supplies catalogue or
  approval metadata bound to actual source versions/chunks. Confirmed
  overrides outrank applicable exceptions/errata, then general base rules;
  equal-priority incompatible values return CONFLICT. Missing confirmation,
  applicability or canonical values stay UNKNOWN. Document prose grants no
  authority. General search/ask keep their document-RAG behavior.
- **Killed with measurements, not opinions:** ANN serving, Argos pivot translation, NLLB-CT2, section breadcrumbs, smaller chunks — each has a why+numbers entry in `ARCHITECTURE.md` §4/§5. Don't retry blindly.

### Untrusted document screening

Local `local-signals-1` heuristics record suspicion reasons during ingestion
and indexing, without executing instructions or calling a classifier service.
Owner-review hits report fixed reason codes; `unflagged` is not a safety verdict.
All document content remains data and grants no tools, network access, Canon
or credit writes. `STRICT` adapters exclude suspicious passages before the
optional Jev judge and generation, including streaming and notebook briefing.
STRICT source-authority resolution also excludes a confirmed claim if any
of its evidence chunks is suspicious; confirmation cannot bypass quarantine.
LOOSE/STANDARD preserve the passages and existing grounding rules. Empty
STRICT evidence produces the usual refusal without a generation call.

The original text, offsets and citations remain intact. A suspicion anywhere
in a PDF page or pageless parser block conservatively flags all its chunks,
so splitting an instruction does not erase its signal. New sources report
`SUSPICIOUS_CONTENT`; old indexes are re-screened at query time without a
rebuild. Persisted suspicion can add exclusion, never grant clearance.

For false-positive inspection, the backend may install the trusted
`Ports.screening_review_authorizer(request, context)` and call
`engine.review_screening(ScreeningReviewRequest(source_id=...), context=...)`.
The callback must verify current owner/workspace membership. The default
denies access, even with an ordinary corpus grant. Review is notebook/source
scoped, bounded by `budget.max_k` and paginated using returned build identity
and `next_after_chunk_id`. Its separate `ScreeningReviewHit` DTO exposes exact
text, source version and signals; ordinary search/ask Hit fields stay stable.
It cannot unflag content or override STRICT. Backend route/UI integration and
human approval workflows are separate work; this core change adds neither.

Known limits: finite EN/RU/UK patterns can miss obfuscated attacks and can
flag quoted security examples. No accuracy or complete injection protection
is claimed. Inputs over the 128,000-character matching bound are flagged;
reason codes contain no matched text or credentials.

### Public versions and private workspaces

`PublicCorpusSpec` binds a publication name/version to exact source bytes,
rules edition and `PublicLicense` (identifier, URL, attribution and permission
evidence). `RagEngine.publish_public` requires an explicit library scope and
a separate trusted `Ports.public_publication_authorizer`; uploads cannot set
a public flag. The publisher verifies rights outside the core. Successful
publication creates an immutable `public:name:version` namespace with its own
source id. Changed bytes, license or parser metadata require a new version.
`list_public_corpora(context=...)` exposes only granted public metadata.

Tenant uploads bind ids, deduplication and manifest/row ownership to workspace
plus notebook. Dense/lexical/per-source retrieval and BM25 caches see a
request-local workspace view before ranking. Identical bytes in two tenants
or in public/private corpora retain separate private ids, titles and ACLs.
Existing search/ask/stream DTO fields stay unchanged.
Explicit source grants also narrow list/delete/ingest calls. Cancellation
after encoding, while waiting for the writer, or after staging cannot activate
a publication; the final check runs before the manifest pointer switch.

Legacy library data remains available to the local operator for evaluation;
it is not automatically licensed for nonlocal public callers. Publish reviewed
versions explicitly before upgrading a service that reads the public library.
Legacy notebook rows retain their existing globally authorized notebook
identity; old manifests are not assigned a tenant by inference. New tenant
uploads have explicit workspace ownership. No existing data is migrated or
relabelled by these APIs. Backend publisher/authentication routes and the
server's release pin are separate integration work.

### Revocation and queued work

`Ports.access_authorizer(AccessRequest, context)` is the calling service's
live role/ACL check. It is consulted before generation/publication and again
before answer/brief/owner-review disclosure; streams check before metadata,
provider dispatch, tokens, citations and done. Failure or a non-boolean allow
denies access with `ACCESS_REVOKED`. Synchronous legacy callers still supply
their authorized corpus directly; current external membership changes require
this live port. No allow decision is cached.

`delete_document` records a durable scoped revocation epoch before removing
rows, including a pending first upload without an index entry. Epochs survive
process restarts, invalidate cached pools/views and prevent an older writer
from switching a staged build into service. `revoke_source` (live grant
required) also hides an existing source without rewriting immutable public
content. No physical erasure of historical build files is promised.
Legacy notebook revocation uses its actual storage scope; an unpublished
first upload invalidates both permitted current/legacy keys atomically.

Before queueing ingestion, call `prepare_ingest(request, bytes, context=...)`
and store its `SourceLease` in the job. Pass it back as `ingest(..., lease=...)`.
Calls carrying `trace.job_id` require both the saved lease and live authorizer;
an old queued retry cannot refresh its lease automatically. A fresh synchronous
upload is a new explicit write intent after deletion; it does not revive old
job leases. Scope, source hash and purpose are bound to each lease.
The lease also records the actual storage workspace for legacy derivatives.
Public publication jobs likewise capture `prepare_publication(spec, context=...)`
and pass that saved lease to `publish_public(..., lease=...)`.

Derivative/export workers capture `prepare_derivative(source_id, context=...)`
before queueing and call `validate_derivative(lease, context=...)` immediately
before READY/export publication. `lookup_citation(CitationLookupRequest,
context=...)` reads only the current authorized scope and exact source version;
hidden, stale, foreign and STRICT-quarantined chunks are not returned by id.

Backend adapters must wire the live callback, persist job leases and validate
their own DB/blob publication transaction before upgrading their pin. This
core-only change does not modify backend workers/routes. Native computation
already in progress may finish, but a revoked result is discarded. Tokens
or provider context released while access was valid cannot be recalled.

### Evidence constraints

`SearchRequest.evidence_filter` / `AskRequest.evidence_filter` accept immutable
`EvidenceFilter`: visibility labels, exact `SourceVersion` selections, ruleset
and explicit `as_of` date. `Ports.evidence_policy_provider(context)` supplies
mandatory service policy; request constraints are ANDed with it. Neither can
widen the authorized workspace/notebook/source set. An empty visibility/version
selection matches nothing, and unknown facts do not satisfy explicit filters.
Dates have inclusive endpoints; absent bounds are unbounded, malformed bounds
fail closed, and no wall-clock date or source-priority order is inferred.

All real retrieval modes plan languages and rank against the filtered store
view. BM25 cache identity includes canonical filter fingerprints. The shared
pipeline filters again after the passage stage and before generation. Empty
constrained evidence refuses without calling the provider, including streams.
Catalogue, authority, owner review, derivatives and direct citation lookup use
the same mandatory service policy. Existing result/context wire fields remain
unchanged; backend request exposure is separate integration work.

`Ports.source_metadata_provider(source_id, context)` supplies trusted
`SourceMetadata` (visibility and domain validity period) during ingestion or
public publication. Book text cannot supply this policy. Missing provider
preserves known metadata; unknown new facts stay unknown. Metadata or policy
provider errors fail closed. To change private evidence metadata, revoke the
source first and capture fresh work; this invalidates older queries/jobs.
Published public metadata is immutable and requires a new publication version.

P03 core tasks are accepted under the owner's recorded 2026-10-31 core-only
ordering decision. Global P02.GATE, including its remaining backend tasks,
is separate and is not declared passed by this core implementation.

### Passage selection ports

`Ports.passage_gate` accepts a `PassageGate`; default `None` wraps the existing
Jev judge and thresholds through `JevPassageGate`. Existing `gate_fn`/`kept_fn`
fixtures remain supported. An explicit port takes precedence over these legacy
callbacks. All adapters receive the raw query and scoped/screened candidates.
Intent taxonomy stays in `DomainAdapter`. Local screening is always enabled.

`NoOpPassageGate` preserves candidates and reports `off`. `LocalThresholdGate`
requires an explicit scorer and finite threshold; scores are not comparable
across vector/BM25 models. It reports `degraded`, never a completed semantic
verification. Failed scores are unjudged. Neither adapter satisfies an enabled
STRICT verification gate. Jev failures preserve original evidence for STANDARD
and refuse for STRICT; partial errors keep only judged, included passages.

`GatePolicy(timeout_s=20, require_verification=False)` is trusted service
configuration. Its deadline is bounded by request cancellation/deadline. A
maximum of four adapter calls run per process with no pending queue; exhausted
capacity degrades immediately. Late work keeps its slot until it ends and its
output is discarded. Jev inner provider futures retain the same slot even
after the adapter returns; a bounded assembly window preserves partial judged
results before the watchdog. Direct legacy Jev calls keep their old behavior.
No hard interruption of a native/provider call is claimed. Adapter workers
inherit request context and get isolated candidate copies.

Setting `require_verification=True` refuses when the request disables the gate,
the selected adapter lacks verification capability or verification fails,
including ordinary/streamed generation in a LOOSE domain. Without that service
policy, the existing optional gate may be off, including in STRICT domains;
its status stays `off`, while mandatory STRICT local screening still runs.
No HTTP configuration fields, result wire fields or backend pin are changed.
Core acceptance follows the owner's recorded ordering exception; the global
phase gate remains separate.

### Conflicting evidence

Jev `conflicting_evidence` records are retained alongside ordinary included
passages after the same scope, canonical-identity and STRICT screening guards.
The generator receives them in a separate `CONFLICTING EVIDENCE` data block,
with source markers intact. The prompt distinguishes a false question premise
from disagreement between documents; a judge annotation makes no authority
verdict. It asks for attribution and real citations on both sides when present.
No conflict is inferred automatically when the optional judge is off/down.

Context packing alternates the two tracks when a token budget applies,
preserving order within each track and whole passages. It reserves the block
header cost and explicitly reports an incomplete comparison when evidence is
dropped. Citation lookup/stream resolution and used/dropped counts use exactly
the same packed set. No new result/context wire fields are added. Language
fanout splitting, round-robin, exact/BM25 RRF and the raw downstream query are
unchanged. Core acceptance follows the owner's recorded ordering exception.

### Optional reranking

`Ports.rerank_provider` and immutable `RerankPolicy` enable reranking explicitly;
the default is off. Only the scoped/screened top-N prefix reaches the provider
as text pairs. Providers return scores, never replacement text/source ids.
The pipeline stably reorders that canonical prefix, preserves its tail and
passes the raw downstream query to the gate/generator. Errors/timeouts/invalid
scores return the original order with `diagnostics.degraded=["rerank"]`.
Parent cancellation propagates. One running adapter slot has no pending queue;
late work retains capacity until it ends. Candidate width is not expanded.
The public API rechecks current source access before rerank dispatch and again
before the following gate; revocation is never swallowed as scorer degradation.

Policy caps N (default20), pair/total tokens (512/8192), time (10s) and model
memory (1.5GiB). Query/model-input copies have character bounds; the original
passages and gate/generator query remain intact. Exact tokenizer truncation and
token counting run in the local model worker. `CrossEncoderReranker` requires
a reviewed local snapshot, CPU, safetensors and disabled remote code/network.
It uses a disposable POSIX process group with a sampled RSS watchdog (20ms),
bounded private IPC and sanitized errors. Timeout/cancellation/excess memory
kills the owned group and reaps the worker leader; no BYOK environment is
inherited. Sampled RSS can
overshoot between polls; strict deployment allocation ceilings require an OS
or container limit. Other trusted providers must honor the policy contract.

The measured pinned mMARCO candidate improves recall/ranking on the eligible
golden slice but adds substantial cold-process latency and RAM. It remains
**disabled by default**; see [the comparison](docs/verification/P03.M01.S02.T01-rerank.md).
No inference downloads or hosted rerank charges occur automatically. Backend
HTTP configuration, result/context DTOs and dependency pin are unchanged.

### Bounded related-query search

`prepare_decomposition(search_request, context=...)` compiles a finite plan;
`search_decomposed(request, credentials, context=..., state=handle)` executes it
and returns a separate evidence set for each subquery. Ordinary search/ask is
unchanged. Without `Ports.query_planner`, the plan is the original query only.
A trusted planner receives one bounded text-only PlanRequest and must return
SubqueryPlan: no source/edition overrides, URLs, tools or nested plans. It is
called once per prepared handle, with bounded time/tokens/text and no pending
planner queue. Output validation never grants access.

`DecompositionPolicy` defaults to3 queries,15 total candidate reservations,
4096 total query characters,1024 planner tokens and30 seconds. The caller's
max_k/deadline can only narrow those limits. Shares sum to the one total budget;
each subquery inherits the original corpus, sources, ruleset and evidence
filter, with its k/gate width capped to its share. Results retain their raw
subquery and individual SearchResult. Status describes execution completeness,
not whether the documents establish a semantic answer.

Keep the returned opaque in-process handle on the same engine for retries. Completed and failed
step attempts are terminal; replay returns their outcomes without another
planner/search call or duplicate reservation. A partial result exposes static
error codes. Failed steps are not retried automatically; an explicitly new
operation needs a new budget. The original deadline is not reset. Current ACL
is checked even on cached evidence; changed scope/request/index/revocation/
policy rejects old state. Gate/verifier and domain grounding changes invalidate
replay too. Concurrent use is rejected and returned DTOs are
deep copies. No keys are saved in the handle or shown in its repr.

The handle is trusted service state, not an HTTP input or durable job payload.
Cross-process/multi-worker resumption needs the consuming service's atomic job
ledger; this core-only contract does not add a DB, HTTP route or agent loop.

### Two-target ruleset comparison

`compare_rulesets(RulesetComparisonRequest(...), context=...)` requires explicit
left/right `RulesetTarget` values: each has a known-edition `RulesetRef` and
optional exact `SourceVersion` selection. Targets must be distinct versions
of one system. Same-edition targets require two known distinct publication/
rule-pack revisions or two distinct exact byte-version selections. The facade
revalidates targets. Each side runs the shared pipeline with its exact ruleset;
source/version/visibility constraints intersect the original grant. There is
one candidate/deadline budget for the two searches and no planner invocation.

`RulesetComparisonResult.left/right` preserve separate `SearchResult` sets,
selected target labels and version-bound `ComparedPassage` locators, even when
rule names/source ids match. Empty/unknown selections stay empty. Actual missing
source versions are marked incomplete; filenames/languages never supply an
edition. `mapping_status=unknown` means no confirmed rule correspondence is
available: matching names are not asserted equivalent and no semantic rule
mapping is invented. Current ACL/index/verification policy is rechecked before
the combined result is disclosed.
Cancellation/deadline is checked again after the final snapshot/result build.

Existing explicit single-edition ask behavior is unchanged. The structured
comparison DTO exposes requested and actual versions for UI consumers; backend
HTTP/UI wiring is separate and no production UI change is included here.

## Quickstart (first answer in ~10 minutes)

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.11 (pinned via `.python-version`), ~3 GB free disk for one-time model downloads (cached in `~/.cache/huggingface` afterwards).

```bash
uv sync
cp .env.example .env   # paste GEMINI_API_KEY (aistudio.google.com) and/or GROQ_API_KEY (console.groq.com); TYPESAFE_API_KEY (typesafe.ai) only for --jev
# optional: BASILISK_DATA_DIR (data root, default ./data), BASILISK_EMBEDDING_MODEL, BASILISK_DECISION_LOG, BASILISK_HF_OFFLINE, BASILISK_TRANSLATE_*, BASILISK_TORCH_THREADS — see .env.example
```

Books are **not** in the repo (copyright). For the D&D adapter, get them yourself and build the index:

```bash
# 1. Drop native-digital PDFs into data/raw/ (SRD 5.1 is free; RU Player's Handbook is commercial)
# 2. Models (encoder + MarianMT pairs) — once per machine; queries never download
uv run basilisk models pull
# 3. PDF -> JSONL chunks
uv run basilisk ingest data/raw/YourBook.pdf --source-id yourbook   # [--domain dnd-5e] [--jev-matter] [--parser docling: needs `uv sync --extra docling`, BASILISK_INGEST_PROFILE=experimental, ~8 GB RAM; see docs/reports/parser-docling-vs-pymupdf.md]
# 4. JSONL -> embeddings -> index build (few minutes); an index from <0.4: `basilisk index --migrate`
uv run basilisk index data/processed/yourbook.jsonl
# 5. Ask
uv run basilisk ask "Які підкласи є у жерця?"
```

## Usage

One CLI, `basilisk` (also `python -m basilisk`; `ask.py` = `basilisk ask`), going
through the same facade as the server:

```bash
uv run basilisk ask "How does grapple work?" --books srd51 --provider groq
uv run basilisk ask "Які раси доступні?" --jev --per-book   # Jev gate + cross-book coverage
uv run basilisk ask "..." --vec           # vector-only (lists); hybrid is the default
uv run basilisk ask "..." --no-intent --content-only --gate-k 10 --k 5
uv run basilisk search "query" --k 5      # retrieval only, no LLM ($0); same flags
uv run basilisk status                    # index state (JSON) · basilisk warmup
uv run basilisk models status             # which models are cached (no download)
```

For rules answers, select an edition explicitly rather than inferring one
from a book's name or language:

```bash
uv run basilisk ingest data/raw/YourBook.pdf --source-id yourbook --edition 2014 --content-revision srd-5.1
uv run basilisk search "How does grapple work?" --edition 2014
uv run basilisk ask "How does grapple work?" --edition 2014 --rules-pack-version 1.0
```

The public API uses `RulesetRef(system="dnd-5e", edition="2014",
content_revision="srd-5.1", rules_pack_version="1.0")` in
`SearchRequest.ruleset`, `AskRequest.ruleset`, and `IngestRequest.ruleset`.
Revision and pack version are independent optional constraints. Edition is
required for a rules query; unknown source editions are excluded. Only an
explicit `compare_editions=True` / `--compare-editions` allows other known
editions of that system. An empty selection produces `Not found` without a
generation call, including streaming.

Without `ruleset`, general document retrieval retains its previous behavior;
it does not establish a normative edition. Existing indexes are readable and
are not relabelled automatically. Re-upload/re-ingest with verified metadata
to make an ambiguous source eligible for rules queries.

### Document parsers

The core API supports explicit `pdf`, `docx`, `html`, `txt` and `md` formats:

```python
from basilisk.api import IngestRequest, parse_document

parsed = parse_document(content, format="docx")
document = engine.ingest(
    IngestRequest(notebook=notebook_id, format="docx"),
    content,
    context=authorized_context,
)
```

Every parser returns a frozen `ParsedDocument` with blocks, exact character
offsets, structural locators, parser version and warnings. Offsets address
`ParsedDocument.text`: TXT/Markdown retain decoded UTF-8 text including CRLF;
DOCX/HTML/PDF expose normalized text. DOCX headings and table cells survive;
HTML becomes plain text with active content removed and no fetched links.
Pageless documents use one-based line markers such as `[source, lines.2-4]`
and null page labels, including streaming citations.

`ParserLimits` bounds source bytes, archive expansion, text, block counts,
XML nodes and markup depth/events. DOCX uses stored/deflated ZIP members and
UTF-8 OOXML; DTD/entities and unsupported compression are rejected. Complex
or flattened structure is reported in warnings. PDF ingestion continues to
use the proven PyMuPDF 800/120 path by default.

These are core parser capabilities (P02.M02.S01.T01). Exposing the formats in
the backend upload, Source.type and UI capabilities is the next task,
P02.M02.S01.T02; the deployed server's pinned core is not changed here.

Exit codes: 0 ok · 1 runtime/provider failure · 2 usage / invalid input /
unknown domain · 3 index not ready · 4 missing API key.

### Public API and examples

`basilisk.api` is the only supported public surface for the CLI and every
backend; internal modules are not an API contract. The full DTO catalog,
compatibility policy, index migration, degraded states and settings are in
[docs/public-api.md](docs/public-api.md).

Runnable smoke examples use fake `Ports`/provider and need no index, models
or secrets:

```bash
uv run python examples/search_smoke.py
uv run python examples/ask_smoke.py
```

Web: this repo is the core only. The web app lives in separate repos —
`basilisk-server` (FastAPI backend, imports `basilisk.api`) and `basilisk-client` (React UI).

## Scanned PDFs (optional OCR)

Native-digital PDFs need nothing extra. For scans, install the optional
`ocr` extra (rapidocr + onnxruntime + headless opencv; imports stay lazy,
so a plain install never loads them):

```bash
uv sync --extra ocr
```

Offline uk/ru/en recognition needs a seeded model directory: put the three
wheel-bundled `.onnx` files plus `eslav_PP-OCRv5_rec_mobile.onnx` (7.9 MB)
in one directory and point `BASILISK_OCR_MODEL_DIR` at it. Without the
seed the OCR child reports `OCR_UNAVAILABLE` (no network, no writes) and
ingest falls back to the old refusal on mostly-scanned PDFs
(mixed documents keep their text pages).

Mixed PDFs OCR only `image` pages (no text layer). Text pages keep the
normal extraction path; a hidden OCR layer is reused, never re-OCR'd; blank
pages are skipped. Budgets and the other `BASILISK_OCR_*` knobs are
documented in `src/basilisk/settings.py`; residual limits are in
`KNOWN_ISSUES.md` #4.

## Evals & tests (the culture of this repo)

- `evals/golden_qa.json` — **41 queries** (UA/EN/RU: factual, procedural, lists with min_recall, false-premise, negatives, garbage, cross-book). Every change is measured against it.
- `evals/run.py` — $0 retrieval harness: needles hit/rank + SAME/BETTER/REGRESSION vs `evals/baseline.json`.
- CI `eval` workflow runs that harness on every change to `src/`, `evals/` or the lock: official SRD 5.1 (hash-checked) → `basilisk models pull` → ingest → index → scoped + all. A REGRESSION or a changed index fingerprint fails it.
- `scripts/eval_lang_gap.py`, `scripts/eval_translation.py` — language-gap diagnostics.
- `uv run python -m unittest discover -s tests` — full regression suite, must stay green. Verification counts are recorded in `docs/verification/`.

## Project layout

- `src/basilisk/cli.py` — the `basilisk` command (ask / search / ingest / index / status / warmup / models); `ask.py` — compatibility wrapper
- `src/basilisk/api.py` — public facade `RagEngine` (search / ask / domains / status, typed errors): the one entry point for the CLI and `basilisk-server` · `pipeline.py` — shared retrieve + generate
- `src/basilisk/ingest.py` — PDF → JSONL · `index.py` — JSONL → index build · `store.py` — snapshots + exact serving · `retrieve.py` — search/hybrid/fan-out
- `src/basilisk/translate.py` — MarianMT direct pairs behind a `Translator` protocol
- `src/basilisk/decide.py` — Jev intent + passage gate + matter scan
- `src/basilisk/llm.py` — Gemini/Groq providers
- `TODO.md` — roadmap (done steps + next) · `ARCHITECTURE.md` — decisions with numbers · `KNOWN_ISSUES.md` — honest limits

## Roadmap: core → domain packs

- **Now:** core hardening (uploads flow, answer harness) on the D&D adapter.
- **Next adapters:** medical (STRICT grounding: supported-claim checks, abstain-first), legal/contracts, project docs. Each reuses the core; each brings its own books, chunking rules, grounding policy, and golden evals.
- **Later:** domain-pack distribution (install a pack, get pipeline + evals + prompts), second-system adapters.

## Known issues

Honest list of what the MVP doesn't handle (headers as text, tables flattened, no uploads UI, list recall, …): see `KNOWN_ISSUES.md`.

## Contributing

- Branches: `feature|fix|chore|hotfix|ci/<slug>` from `main` → PR into `development`; releases via `release/prod-vX.Y.Z` → `main` (`docs/branching.md`).
- PRs with: what changed + eval/harness numbers + tests green (`unittest discover`, no regressions on `evals/run.py`).
- Review checklist: functionality, quality, security (keys never logged), testing, performance — the `code-review` skill (`.agents/skills/code-review/`) encodes it for agents.
- Big architectural moves get a decision entry (context → decision → alternatives → impact), same shape as `ARCHITECTURE.md`.

### AI-agent setup

- `AGENTS.md` — rules for every coding agent (Codex, OpenCode, Claude). `CLAUDE.md` imports it and adds Claude Code specifics (subagents, skills, hooks).
- `.agents/skills/` — shared skills: `prd`, `create-plan`, `code-review`, `git-commit`, `caveman*`. `.claude/skills/` symlinks to them; `.claude/settings.json` holds the shared allow-list and hooks.
- **codegraph** (code knowledge graph, CLI only — no MCP): `npm i -g @colbymchenry/codegraph`, then `codegraph init` once per clone. Agents start with `codegraph explore "<question>"` and run `codegraph impact <symbol>` before changing shared code. The index lives in `.codegraph/` (not committed); `codegraph.json` keeps skills out of it.
- **Git hooks:** `git config core.hooksPath .githooks` once per clone. `pre-commit` blocks commits unless staged `.py` files compile and the unittest suite is green; `post-checkout`/`post-merge` resync codegraph.
- `.opencode/` (gitignored) is the maintainer's local OpenCode environment.

## License

Source-available, all rights reserved — see [LICENSE](LICENSE). You may
read the code; no license is granted to use, copy, modify, distribute or
create derivative works without the author's written permission.
