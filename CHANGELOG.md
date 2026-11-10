# Changelog

All notable changes to the basilisk core. Versions are git tags on `main`
(`vX.Y.Z`), pre-releases `vX.Y.Z-rc.N` on `development`; basilisk-server
pins them. Release flow: `docs/branching.md`.

## [Unreleased]

## [0.8.0-rc.6] — 2026-11-10 (pre-release: tag on `development`)

### Added
- Public `basilisk.api` contract documentation and no-secret examples
  (P03.M04.S02.T02): DTO catalog, compatibility rules, index migration,
  degraded states, settings and fake-`Ports` search/ask smoke scripts.
- Core contract regression report (P03.M04.S02.T01): 1286 core tests,
  153 focused contract tests, 39 server RagCore/OpenAPI tests and the
  SRD eval gate; answer quality remains known-red and is not counted as a
  contract failure.
- Privacy-safe shadow evaluation core (P03.M04.S01.T04): consented and
  anonymized samples only, separate sample/retention budgets, 0600
  hash-only artifacts outside the repo, manual triage that never writes the
  golden set, and a source-deletion hook called before document removal or
  revocation.
- L2 judge calibration harness and reviewed label sample (P03.M04.S01.T03):
  existing claim verifier, 27 reviewed claims (21/3/3), agreement 0.852 /
  kappa 0.571 / macro recall 0.556 (one measured run; the provider is not
  bit-deterministic), versioned prompt/model and a confusion/error report.
  The stronger gate (50/5 or majority+0.10, agreement 0.85, kappa 0.6,
  macro recall 0.75, class recall 0.5) keeps L2 report-only; it never
  replaces the deterministic gates.
- Separate-class quality gate (P03.M04.S01.T02): edition/class/acceptance
  tags on the golden set, a composed deterministic access-safety suite
  (ACL, source lifecycle, evidence filters, scans/tables, conflicts,
  prompt injection) and `evals/gate.py` with independent retrieval, answer
  and access verdicts. The first SRD-only run is honestly red on answer
  structural checks while retrieval and access safety pass.
- Versioned first answer baseline and deterministic offline L1 replay
  (P03.M04.S01.T01): 39 recorded SRD-only answers keyed by exact
  prompt/context, with stale/corpus/refusal guards and no provider call on
  replay. The first run is honestly FAIL on the unchanged thresholds
  (citation 0.739, honest refusals 0.833, corrections 0.200).
- Explicit protected format2 checkpoint/replay/cutover/rollback (P03.M03.S01.T03):
  immutable sidecar integrity/catalog, retained checkpoints, expected-version
  fencing and required current revocation ledger. Live-pointer schema and
  legacy behavior remain compatible; no new store or ANN.
- Selected exact adapter count/filter/version contracts (P03.M03.S01.T02)
  and nested metadata copy isolation for dense/lexical results and BM25 caches.
  Existing upsert/delete and shared retrieval paths remain the implementation.
- Reproducible exact-store comparison (P03.M03.S01.T01), including current
  format2, historical ChromaExact, Qdrant and pgvector under identical scopes.
  ADR-0009 retains one format2 backend; no default/ANN/storage migration.
- Explicit two-target ruleset comparison (P03.M01.S02.T03): separately scoped
  edition/version evidence with UI-ready target labels and exact chunk locators.
  Matching names/source ids remain separate; missing version facts and unknown
  rule correspondence stay explicit. Existing ordinary ask behavior is intact.
- Explicit finite query decomposition with shared budgets and per-subquery
  evidence (P03.M01.S02.T02). Text-only plans cannot change corpus/edition/source
  grants or introduce URLs/tools. Same-handle retries reuse terminal steps and
  reservations; current ACL/index/policy checks protect cached evidence.
- Opt-in bounded RerankProvider and disposable CPU CrossEncoder worker
  (P03.M01.S02.T01). Scores only reorder canonical scoped candidates; limits
  cover N/tokens/time/RSS, failures retain original order with degradation.
  A measured mMARCO candidate improves the evaluated recall/nDCG slice but
  remains disabled by default because of cold-worker latency/RAM overhead.
- Scoped conflicting-evidence track in generation prompts, with balanced
  context packing and real citation resolution for both ordinary/conflict
  passages (P03.M01.S01.T03). False-premise/negative raw queries,
  fanout width, round-robin and RRF remain unchanged; budget omissions are
  explicit, and judge annotations do not establish source authority.
- PassageGate port wrapping the existing Jev judge; explicit no-op/local
  threshold adapters, bounded deadlines/concurrency and trusted verification
  requirements (P03.M01.S01.T02). Optional failure preserves raw
  evidence for STANDARD; missing required verification refuses. Local relevance
  and disabled checks never report semantic verification success.
- Conjunctive evidence constraints for visibility, exact source versions,
  ruleset and explicit applicability date (P03.M01.S01.T01).
  Trusted policy intersects requests before ranking/source planning and after
  optional stages; canonical filter fingerprints isolate lexical caches.
  Source metadata comes from a trusted port; errors fail closed. Core tasks
  accepted under the owner's 2026-10-31 ordering exception; global P02.GATE
  and backend acceptance remain separate.
- Durable source revocation epochs and scope/version-bound queued work leases
  (P02.M03.S02.T03). Old ingest/reindex work cannot resurrect a deleted source;
  live ACL checks guard publication and response/stream disclosure. Derivative
  validation and exact current citation lookup provide worker/export boundaries.
  Job calls require saved leases and a live authorizer; backend wiring precedes
  upgrading the core pin. Existing result/context wire fields remain unchanged.
- Immutable public publication namespaces with caller-verified license/rights
  metadata and a separate publisher grant (P02.M03.S02.T02). Private uploads
  bind ids/dedup/ownership to workspace; request-local views isolate vector,
  lexical and cache paths. Legacy unlicensed library rows stay local-only.
- Versioned local untrusted-content signals (P02.M03.S02.T01), preserved
  alongside original page/block chunks and rechecked on existing indexes.
  STRICT excludes suspicious evidence from judge, answer, stream and brief.
  Separate default-denied owner review exposes scoped original text and
  reasons without clearing signals or granting execution rights. Heuristic
  coverage is intentionally limited and is not a guarantee of safety.

## [0.8.0-rc.4] — 2026-11-03 (pre-release: tag on `development`)

### Added
- Text provider port (P03.M02.S02.T01): Anthropic and generic
  OpenAI-compatible adapters, capability matrix, safe errors and stream
  cancellation; model names come from configuration.
- Backend-allowed routing (P03.M02.S02.T02): `ExecutionPolicy` with a
  bounded fallback only before the first answer token; provider attempts
  carry the request id.
- Contextual history budget (P03.M02.S02.T03): the full prompt fits the
  model window minus the completion reserve; deleted-source turns are
  scrubbed server-side.
- Cost and cache telemetry (P03.M02.S02.T04): cached input tokens,
  provider-specific usage fields, actual vs estimated usage, and an
  opt-in ready-answer cache keyed on scope/ACL/corpus/ruleset/prompt/
  model/locale.

## [0.8.0-rc.5] — 2026-11-03 (pre-release: tag on `development`)

### Fixed
- `basilisk.__version__` now comes from the installed distribution
  metadata instead of a hardcoded string, so it always matches the tag
  the server pins. Supersedes rc.4 (same features, correct version).

## [0.7.0-rc.3] — 2026-10-30

### Added
- Explicit scoped source-authority resolution (P02.M03.S01.T03): verified
  metadata stays separate from document content; exact edition/scope/rule
  applicability precedes priority. Version-bound confirmed overrides,
  exceptions/errata and base rules resolve deterministically or return
  CONFLICT/UNKNOWN. Public facade checks every evidence chunk and preserves
  tenant/source filters, cancellation, deadlines and evidence budgets.

### Fixed
- DOCX numbered paragraphs retain list structure and report unresolved labels;
  ignored numbering/style parts warn about potentially inherited numbering.
  Parser version docx-xml-2 invalidates old core ingestion manifests without
  changing source text. Multilingual fixture coverage lives in server
  P02.M02.S01.T03; READY server Sources need an explicit re-index to migrate.

## [0.7.0-rc.2] — 2026-10-30

### Added
- Versioned adapter glossary uk/ru/en, protected terminology around MT,
  lexical expansion and public term lookup (P02.M03.S01.T02).
- Shared parser contract for PDF, DOCX, HTML, TXT and Markdown
  (P02.M02.S01.T01): immutable ParsedDocument blocks with exact offsets,
  structural locators and warnings; bounded archive/XML/HTML processing,
  active-content removal and strict UTF-8. Explicit-format core ingestion
  indexes pageless documents with real line citations in ordinary and
  streamed answers; default PDF parsing and chunking remain unchanged.
- Explicit ruleset selection (P02.M03.S01.T01): frozen `RulesetRef` with
  independent system, edition, publication revision and executable rules
  pack version. Source metadata is never inferred from adapter defaults,
  titles or language. Rules queries filter one pinned index build before
  vector/BM25 ranking and translation fan-out; scoped BM25 caches cannot
  leak another edition. Compare mode is explicit; unknown editions stay
  excluded. Empty selections refuse without generation. CLI flags and
  additive citation/document provenance expose the same metadata.
- Keep the proven default (P02.M01.S02.T03).
  - `BASILISK_INGEST_PROFILE=baseline` (the default) ignores any
    experimental ingest option with a warning (Docling, another chunk
    size) and returns ingest to PyMuPDF 800/120; `experimental` lets
    them through.
  - The same bytes in the same notebook are not re-indexed while their
    parser and chunker versions match today's. When the versions differ,
    the document is rebuilt in place in one build switch
    (`add_document`, `RagEngine.ingest`); documents stored before
    provenance are kept.
- Domain units (P02.M01.S02.T02).
  - The D&D adapter recognises spells, monsters and magic items by how SRD
    prints them (`UnitPattern`, `unit_patterns`, `unit_lines`); a heading
    starts a section.
  - Every chunk carries `section_path` (section, unit title) and the new
    `unit_type` (also stored in the index rows). A spell split across
    chunks keeps its title in each.
  - Chunk text is unchanged (byte-identical on SRD 5.1): breadcrumbs in
    the text stay killed (ARCHITECTURE.md §4).
  - SRD 5.1 counts at block level: 295 spells, 238 items, 311 stat blocks.
- Parser port (P02.M01.S02.T01).
  - `ingest_document(..., parser=)`, `parse_pdf(..., parser=)` and
    `basilisk ingest --parser pymupdf|docling`. PyMuPDF stays the default.
  - Docling (`basilisk.docling_parser`, the optional `docling` extra)
    replaces only page → blocks.
  - If Docling is missing or fails, PyMuPDF parses instead: the
    `PARSER_FALLBACK` warning is added and `parser_version` names the
    parser that actually ran.
  - The A/B on SRD 5.1 (Docling: PASS 25 vs 24 but REGRESSION 4, 25× time,
    58× memory) is in `docs/reports/parser-docling-vs-pymupdf.md`;
    `scripts/parser_compare.py` reproduces its probes.
- Import boundary test (P01.M01.S01.T02, DEC-01): the core imports no web
  framework, ORM, database driver, queue, billing/identity library or
  basilisk-server code, and no module is named after a backend concept
  (campaign, character, billing, user, …); the scanner is tested on a
  planted import (`tests/test_import_boundary.py`).

## [0.7.0-rc.1] — 2026-10-27 (pre-release: tag on `development`)

### Changed (breaking)
- **Every `RagEngine` data call takes a required `context:
  ExecutionContext`** (P01.M01.S01.T01, ADR-0008): `search`, `ask`,
  `ask_stream`, `brief`, `ingest`, `list_documents(context=)`,
  `delete_document(doc_id, context=)`. No context → `TypeError`; the
  request outside its `AuthorizedCorpus` (another notebook, the library
  from a notebook corpus) or a `k` over `ExecutionBudget.max_k` →
  `ScopeError` (`SCOPE_VIOLATION`) before retrieval; `sources` can only
  narrow the grant; an explicit value over the budget is refused, a default
  is capped; `budget.deadline_s` stops the call (with a caller's token too:
  the earlier deadline wins). `request_id=` is
  gone: use `context.trace.request_id`. CLI/evals: `ExecutionContext.local()`.

### Added
- `AuthorizedCorpus`, `ExecutionBudget`, `TraceContext`, `ExecutionContext`
  (`fingerprint()` for cache keys), `ScopeError` in `basilisk.api`;
  `QueryOptions.max_k` caps the intent defaults; `CancelToken(parent=)`.

### Security
- Provider/retrieval errors are redacted: any key value of the call (plain
  or URL-encoded) becomes `[redacted]`; an error whose text held a key keeps
  no cause, no context and no frames of the original (no key in a logged
  traceback or a frame-capturing error reporter).

## [0.6.0] — 2026-10-27

### Changed
- **Renamed to Basilisk**: Python package `ragout` -> `basilisk`, CLI
  `ragout` -> `basilisk` (`python -m basilisk`), env prefix `RAGOUT_*` ->
  `BASILISK_*`, public error base `RagoutError` -> `BasiliskError`.
  Historical entries below keep the old names as written; the pre-rename
  record is in git history and `docs/adr/`.

### Added
- Chunk provenance, schema 3 (TZ P02.M01.S01.T01): chunks and index
  rows carry `section_path` (metadata only, empty until structural
  parsing), `bbox_convention` (`pdf_points_top_left`), `source_version`
  (= content sha256), `parser_version`, `chunker_version`, `edition`
  (from the domain adapter; `None` = unknown) and `acl_scope`
  (`library` / `notebook:<id>`); rows also carry `language`. Citations
  and `DocumentInfo` expose the same fields as optional additions. Schema
  1/2 chunks and old manifests still load; chunk IDs are unchanged
  (`make_chunk_id` already hashes content, page and offset).
- Displayed-page citation geometry (TZ P02.M01.S01.T03): block bboxes are
  now mapped through `page.rotation_matrix`, so a citation for a rotated or
  cropped PDF points at the fragment on the displayed page. Chunk text,
  chunk IDs, page labels and char offsets are unchanged; page labels now
  cover PDF roman styles, printed offsets and re-edited sources in fixtures.
  Non-rotated pages produce byte-identical bboxes; rotated pages indexed
  before this change need a re-ingest.
- Index manifest provenance (TZ P02.M01.S01.T02): format-2 manifests
  gain optional `manifest_schema=1`, `corpus_revision`, `content_hash`,
  `chunk_ids`, `parser` (version, bbox convention), `chunker` (version,
  size, overlap), `embedding` (model, dim, tokenizer, normalization, query
  prefix), `chunk_schema` and `index_manifest_id`. `content_hash` hashes
  rows in build order (`id\x1ftext\x1e`), `corpus_revision` the same rows
  sorted and deduplicated, and `index_manifest_id` the canonical config
  JSON. Manifests without the keys still load; the staging build + atomic
  `meta.json` switch is unchanged.
- Notebook briefing (TZ A8.1): `RagEngine.brief(BriefRequest(notebook,
  sources, provider, answer_lang, max_passages))` -> `BriefResult`
  (Markdown with `[book, p.N]`, citations / invalid citations, sources,
  passages). Passages are spread evenly across every document of the
  notebook (equal share each, `studio.briefing_passages`), not ranked by
  a query, then answered on the grounded path (same rules, context budget
  and citation checks as ask). Nothing to brief -> fixed refusal without
  a provider call. Default language: the sources' main language.
- Conversation history (TZ A7.4): `AskRequest.history` (earlier turns,
  `HistoryTurn` user/assistant, up to 20). A follow-up is rewritten by the
  request's provider into a standalone question for retrieval only
  (`followup.standalone_query`, shown as `Diagnostics.standalone_query`);
  intent, the gate and the answer prompt keep the raw question, like
  translation. A failed or implausible rewrite searches the raw question
  (`degraded: rewrite`). The answer prompt gets the last 6 turns as
  reference above the CONTEXT; without history every prompt is unchanged
  byte for byte (same `prompt_version`). Evals: SAME 37 BETTER 2
  REGRESSION 0. The rewrite is one extra provider call per follow-up.
- Notebook isolation (TZ A4.3): index rows carry `notebook` (absent =
  the shared library, so existing builds serve unchanged, no re-index).
  `ExactStore` read methods take `notebook` as a keyword with no default;
  retrieval modes, `QueryOptions.notebook` and `SearchRequest.notebook`
  (validated id) scope a query to one notebook's sources only.
- Documents without a rebuild (TZ A4.2): `index.add_document()` /
  `remove_document()` / `list_documents()` write a new build from the
  live one plus or minus one document (nothing else re-encoded), are
  idempotent by `doc_sha256` per notebook, serialize writers (thread lock
  + flock on `<index>/.write.lock`) and list documents in the manifest
  (`documents`). `ragout index` (full rebuild) carries added documents
  over, re-encoding them only after a model change.
- Ingest as a library (TZ A2.1): `ingest.ingest_document(bytes | path,
  domain=, doc_id=, title=)` -> `IngestResult` (doc id, sha256 of the
  bytes, title, pages, chunks, warnings `PARTLY_SCANNED` /
  `FEW_TEXT_PAGES`). Format judged by the bytes; damaged, encrypted or
  non-PDF input -> `UnsupportedFormatError`, no text ->
  `EmptyDocumentError`; local matter rules only (no page text leaves the
  machine); cancellable between pages. Chunks carry `title`, kept on the
  index row, so citations show the upload's name. `parse_pdf` shares the
  same parser (`_parse_doc`) and is unchanged.
- Documents in the facade (TZ A10.1, ADR-0007): `RagEngine.ingest(
  IngestRequest(notebook=, domain=, title=, allow_scanned=), bytes,
  progress=, cancel=)` -> `DocumentInfo` (stages parsing -> embedding ->
  ready; the same bytes in the same notebook return the existing document
  without parsing), `list_documents(notebook)`, `delete_document(
  notebook, doc_id)`. New error codes: `UNSUPPORTED_FORMAT`,
  `SCANNED_DOCUMENT`, `EMPTY_DOCUMENT`, `DOCUMENT_NOT_FOUND`,
  `INGEST_ERROR`. ragout-server can now build uploads on these.

### Fixed
- Index writes no longer renormalize vectors copied from the live build
  (they drifted by 1 ulp on every add/remove).
- Warm-up probes the language detector (`WarmupReport.language`,
  `language.probe()`): detection never raises, so a detector that could
  not load (a venv upgraded in place from 0.4 lost the `fasttext` module)
  looked like "unknown language" on every query and silently turned the
  translation fan-out off. Found in a live ragout-server smoke test.

## [0.5.1] — 2026-10-25

### Fixed
- Providers that implement only `complete()` / `stream()` without
  subclassing `LLMProvider` (duck-typed fakes, consumer providers written
  for 0.4) raised `AttributeError: no attribute 'generate'` in 0.5.0;
  `completion()` / `deltas()` fall back to them. Found by ragout-server's
  real-core contract test.

## [0.5.0] — 2026-10-25

TZ v2 phase 1 core: structured citations, grounding policy, diagnostics,
cancellation, provider v2, a robust Jev gate, domain-driven languages,
stopwords and text profiles, and an answer harness. Task ids refer to
TZ v2. Upgrading: no re-index (SRD 5.1 ingest is byte-identical);
query translation now decodes greedily (set RAGOUT_TRANSLATE_BEAMS=0 for
the old 6 beams); ragout-server must add the new result fields
(`gate_status`, `diagnostics`, `abstained`, `not_found`, `citations`,
`invalid_citations`, `DomainInfo.settings_schema` / `disclaimer`) and
the `citation` stream event to its strict port before bumping.

### Added
- Domain settings schema and disclaimer (D1.6): `DomainAdapter
  .settings_schema` (JSON Schema object, checked at registration) and
  `disclaimer` (per UI language), served in `DomainInfo` by
  `list_domains()`. D&D offers `sources`, `content_only`, `k` (all real
  request fields) and the SRD 5.1 CC-BY-4.0 notice; `edition` arrives
  with SRD 5.2 (D1.3). ragout-server must add both fields to its port.
- Answer harness L1 (C11.7): `evals/answers.py` judges answers to the
  golden set — citation validity (every marker resolves to a carried
  passage, answers cite at least one), honest refusals on negatives,
  answer language, optional `answer_needles` / `correction_needles` —
  against TZ §1.4 (>= 95% valid citations, 100% refusals). Answers come
  from `evals/answer_cache.json`, keyed by a hash of the exact prompt and
  model, so CI stays $0 and a changed prompt never passes on a stale
  answer; `--record` (manual, your key, paid) fills misses. Runs in the
  Eval workflow and nightly. The cache is empty until answers are
  recorded: the harness then reports NO CACHED ANSWERS, never PASS.
- Structured citations (C9.3): `AskResult.citations` (`Citation`: marker,
  chunk id, source, title, page label, section, quote, bbox) resolved
  against the passages the prompt carried, `invalid_citations` for pages
  the model made up, `not_found` when the model refuses; `StreamCitation`
  events as markers complete in the stream. Passage text is neutralized
  so a chunk cannot forge a `[book, p.N]` header or `---` separator (no
  SRD chunk changes; the D&D prompt format is unchanged). ragout-server
  must pass `citation` events and the new fields on its next core bump.
  The >= 95% valid-citation target needs the answer harness (C11.7).
- Grounding policy (C9.6): STANDARD / STRICT domains get stricter answer
  rules (no outside knowledge, a bare "Not found" instead of a guess) and
  answer an empty CONTEXT with a fixed localized refusal without calling
  the provider; `AskResult.abstained` is the machine signal. LOOSE (D&D)
  keeps its prompt byte for byte. With C8.1 a STRICT domain whose judge
  is down fails closed into a refusal. The 100% "Not found" on negative
  golden queries needs the answer harness (C11.7) to be measured.
- Text profile from the adapter (C4.9): `DomainAdapter.text_profile`
  (`TextProfile`: entry-end punctuation, list bullets, heading length)
  drives heading gluing and list splitting in ingest. The default equals
  the old constants — SRD 5.1 re-parsed in memory gives the same 2,643
  chunks, ids and texts, so no re-index.
- Eval metrics and datasets (C11.6): report-only reciprocal rank and
  nDCG@k (relevance = needle text, `gold_pages` or `gold_ids`), latency,
  a slice table by entry type and language (`--report run.md|run.json`),
  `--dataset <adapter id|path>`, and retrieval-level negatives (`absent`
  terms; g006, g022, g040, g041 now PASS/FAIL instead of SKIP — scoped
  PASS 24/39, SKIP 2). `--quiet` still prints every REGRESSION/ERROR
  entry. `scripts/eval_translation.py` is anchored at the repo and reads
  the manifest via Settings (it only ran from the repo root).
- Cancellation and deadlines (C10.3): `CancelToken` (`cancel()` from any
  thread, optional `deadline_s`) for `search` / `ask` / `ask_stream`,
  checked before intent, search and gate, per translation target, while
  the gate waits (0.1 s poll) and after every streamed chunk; the provider
  stream is closed. New errors `CancelledError` (`CANCELLED`) and
  `DeadlineExceededError` (`DEADLINE_EXCEEDED`). Measured in tests: a
  cancelled stream frees its worker in <= 1 s. `ask()` honors the token
  up to the provider call (a one-piece generation cannot be interrupted).
- Language registry from adapters (C7.4): `DomainAdapter.translation_models`
  and `language_scripts`; `translate.model_for()` resolves a pair (adapter
  first, then the core's uk/ru/en set) for translation, `models pull` and
  fan-out; stopword languages are the adapters' query languages (were
  hard-coded uk/en/ru). `carry_terms` keeps 2-letter acronyms (AC, HP,
  КД) that MarianMT drops. Eval SAME 33, BETTER 2, REGRESSION 0.
- LLMProvider v2 (C9.2): `generate(messages, *, stream, max_tokens,
  timeout, schema)` -> `Completion` | `Iterator[Delta]` with `Usage`
  (input/output tokens, model) for Gemini and Groq (stream usage via the
  final chunk / `include_usage`); SDK clients reused per key hash and
  timeout; `complete()`/`stream()` stay as thin views, and a provider
  that only implements those two keeps working. `diagnostics.usage`
  (`TokenUsage`) reports it for ask and ask_stream. Cost is not computed
  (free-tier BYOK; no reliable price table).
- Result diagnostics (C10.2): `SearchResult.diagnostics` (`Diagnostics`)
  — `request_id` (pass `request_id=` to search/ask/ask_stream), fail-safe
  stages that `degraded` (translate / intent / gate), `timings_ms` per
  stage (intent, language, search, translate, gate, generate), the
  `retrieval_queries` searched per language, and for answers the
  `prompt_version` (adapter@version:hash) and CONTEXT `used_hits` /
  `dropped_hits`. Collected through a ContextVar trace (`ragout.diagnostics`);
  code without a trace pays nothing. ragout-server must add `diagnostics`
  and `gate_status` to its port on the next core bump.

- CI `eval` workflow (C11.4): the $0 retrieval harness on the open
  corpus — official SRD 5.1 (CC-BY-4.0, sha256-checked), `ragout models
  pull` with a cached HF dir, ingest + index, `evals/run.py` scoped and
  all; REGRESSION or a fingerprint change fails. Runs on changes to
  `src/`, `evals/`, `pyproject.toml`, `uv.lock`.

- Chunk schema 2 (C5.1, C4.2): `parse_pdf` adds `schema`, `chunk_id`
  (sha256 of document bytes + page + start + text — re-chunking one page
  never renames the others), `doc_id`, `doc_sha256`, `page_index`,
  `page_label` (PDF page label, else the printed margin number, else
  index + 1), `char_start`/`char_end` (into the heading-glued page text)
  and `bbox` (rects of the PDF blocks the chunk spans). Chunk text is
  unchanged: on SRD 5.1 all 2,643 texts, pages and page types equal the
  schema-1 JSONL. The index uses `chunk_id` and keeps label, offsets and
  bbox on each row; schema-1 JSONLs still index with their old ids.

### Changed
- Intent only with a judge (C8.2): no Jev key means no intent judge —
  skipped at debug level instead of a warning on every request
  (`credentials.MissingKeyError`, a RuntimeError). Real judge failures
  still warn. `DomainAdapter.refuse_intents` lets a domain answer
  `out_of_scope` / `chitchat` without retrieval when the judge is sure;
  D&D refuses nothing (measured false positives).
- Robust Jev gate (C8.1): per-passage error isolation (an unjudged
  passage is excluded instead of opening the gate for all), a 20 s stage
  deadline, 10 s call timeout (was 120 s), at most 8 Jev calls in flight,
  a shared client per key, a degraded mark when the pinned model falls
  back, and STRICT domains fail closed. `SearchResult.gate_status`
  (off / ok / degraded / failed; ragout-server must add it to its port on
  the next core bump). `decide.PassageJudge` / `IntentRouter` protocols
  type the injectable judges. `typesafe-sdk` bounded `<0.8`.
- CONTEXT budget in tokens (C9.4): the answer prompt carries whole
  passages packed by rank into `LLMProvider.context_tokens` (Gemini
  12,000, Groq 4,000; estimate 3 chars/token); a passage that does not
  fit is dropped whole, never cut — the 12,000-char cap cut list_all k=15
  mid-passage. `diagnostics.used_hits` / `dropped_hits` report it.
- Translation service (C7.3): greedy decoding by default (warm p50
  286 -> 179 ms, p95 800 -> 478 ms; golden set SAME 33, BETTER 2,
  REGRESSION 0 on Mac and Linux), opt-in int8 (`RAGOUT_TRANSLATE_INT8=1`:
  p95 341 ms, 300 ms with `RAGOUT_TORCH_THREADS=6`; its output differs on
  x86 — one golden rank lower — so it is not the default),
  an LRU of translations, a negative cache for slowly failed loads, a
  per-request budget (`RAGOUT_TRANSLATE_BUDGET_MS`, 2000), output capped
  at 2 x input + 16 tokens, a warning when a query is cut at 128 tokens
  (`TranslationResult.truncated`), and `translate.service_status()`.
  New settings: `RAGOUT_TRANSLATE_BEAMS`, `RAGOUT_TRANSLATE_INT8`,
  `RAGOUT_TRANSLATE_BUDGET_MS`, `RAGOUT_TORCH_THREADS`.
- Stopwords are a domain setting (C6.7): `DomainAdapter.stopwords`
  (`StopwordPolicy` off | lexical | all, default off), so a new domain's
  vector query keeps "before", "without", "no". D&D stays `all`: raw
  vector queries measured SAME 30 / BETTER 3 / REGRESSION 2.
- Fan-out leaves no empty slots (C6.6): a language group that runs out
  hands its unused share to the groups that filled theirs (`refill`,
  re-searched with a larger k only when needed). k=10 over a 2-chunk EN
  book and a large RU book now returns 10 hits, not 7; the output still
  never exceeds the width. Eval SAME 34, BETTER 1, REGRESSION 0.
- One hit shape in every retrieval mode (C6.5): `store.Hit` (`id` = chunk
  id, `text`, `metadata`, `score`, `score_kind` cosine|rrf,
  `rank_sources` {"vector"|"bm25": 1-based rank}, `page`). Hybrid hits
  now carry the store row's metadata: `lang`, `page_label`, offsets and
  bbox were dropped whenever BM25 had signal, so `api.Hit.lang` was None
  for most hybrid hits. Scores and order unchanged; eval SAME 34,
  BETTER 1, REGRESSION 0.
- Query language (C9.5): detected once per request behind guards
  (`ragout.language`: >= 3 letters, the language's script must match the
  text, score >= 0.5) — "d20?" was Korean at 0.998. The pipeline reuses
  it for fan-out, `query_lang` and the answer prompt (was three
  detections). `AskRequest.answer_lang` (ISO 639-1) overrides it.
  Eval: pipeline scoped/all SAME 34, BETTER 1 ("Яка вартість full plate
  armor?"), REGRESSION 0.

### Fixed
- Offline MarianMT loads called the Hugging Face API: given a hub id,
  transformers 5.x starts a background safetensors auto-conversion even
  with `local_files_only=True` (5 requests per pair, seen on `ragout
  index`). Offline loads now pass the cached snapshot directory, which
  never touches the hub; an uncached pair is `model_unavailable`.
- Index rebuilt from a schema-2 re-ingest of SRD 5.1 (C4.7, local data):
  eval pipeline scoped/all SAME 35, REGRESSION 0, fingerprint unchanged.

### Removed
- `fasttext` (never imported — fast-langdetect bundles fasttext-predict;
  it forced a C++ build) and the unused `model2vec` encoder branch.
  `torch` is declared explicitly. numpy stays `<2` until the measured
  upgrade in ADR-0003 is approved (C1.5).

## [0.4.0] — 2026-10-25

Index storage without Chroma, a thread-safe core for the server, one CLI.
Task ids refer to TZ v2. Upgrading: run `ragout index --migrate` once on
an existing index (or rebuild it), and `ragout models pull` on a fresh
machine.

### Breaking
- Index format 2 (C5.2-C5.4): an index is a versioned build under
  `<data>/index/builds/<id>/` (`vectors.npy` + `chunks.jsonl`) activated by
  an atomic `meta.json` switch (`format`, `build`, `model`, `dim`, `books`,
  `count`, `languages`, `adapters`). Search, BM25 and book lists are served
  from the loaded build (`store.ExactStore`); no JSONL is read on a query.
  A format-1 (Chroma) index raises `INDEX_NOT_READY` with the fix:
  `ragout index --migrate` (reuses the stored vectors — no re-encoding)
  or rebuild. `chromadb` is no longer a dependency (extra `migrate`).
- `build_index()` returns the build id; a failure before the switch
  leaves the previous index serving; the previous build is kept one round.
- An index built with another encoder is refused (`IndexFormatError`,
  mapped to `INDEX_NOT_READY`) instead of serving garbage similarities.

### Added
- `ragout` CLI (`ragout/cli.py`, also `python -m ragout`): `ask`, `search`
  (retrieval only, $0), `ingest`, `index`, `status`, `warmup`,
  `models pull|status`; ask/search go through `ragout.api`; exit codes by
  error class (1 failure, 2 usage/invalid/unknown domain, 3 index not
  ready, 4 missing key). `ask.py` is a wrapper for `ragout ask` (C1.7).
- `ragout.models`: required models (encoder + MarianMT pairs for the
  index's or the adapters' languages), cache status without loading
  weights, `pull_models()` that allows downloads only for that call
  (C7.1).
- `RagEngine.warmup()` → `WarmupReport` (index ready, encoder, BM25 pool,
  MarianMT pairs by `src->tgt`): loads the slow per-process state before
  the first query; never raises, a failed stage is reported and degrades
  at query time (C3.3).
- `ragout.decisions`: `DecisionSink` port with `NullSink`, `JsonlSink`
  (query replaced by a hash + length unless `include_query`), `BoundSink`
  (e.g. request_id), `cli_sink()`; `Ports.decision_sink`,
  `QueryOptions.decision_sink`; `ask.py --log-queries` (C3.4).
- `translate.translate_result()` → `TranslationResult(text, status)` with
  status `translated` / `unchanged` / `unsupported_pair` /
  `model_unavailable` / `failed`; `translate()` still returns text (C7.1).

### Changed
- Lint and types (C1.3): Ruff over the repo (E/F/W/I/B/UP/S/SIM/RUF;
  Cyrillic text rules off) and mypy strict on the public facade, settings,
  credentials, domain and the new modules; both in CI and pre-commit.
  Fixes on the way: `zip(strict=True)` where lengths must match, no
  `assert` for control flow, typed `Ports`.
- The `ragout` console script is the unified CLI; the old retrieval
  debug entry (`python -m ragout.retrieve`, `--hybrid`) is replaced by
  `ragout search` (hybrid by default, `--vec` for vector only).
- Ingest runs the local rule-based matter scan by default; the Jev judge
  (which sends page text to TypeSafe) needs `--jev-matter` /
  `parse_pdf(matter_judge=True)` — a key alone no longer triggers it
  (C4.4, CORE-28).
- The library no longer writes `decisions.jsonl` by itself; only the CLIs
  do (RAGOUT_DECISION_LOG), with hashed queries by default. A failing
  sink (e.g. read-only data volume) no longer makes the Jev gate and
  intent fall back silently (C3.4, CORE-14).

### Fixed
- Translation pre-warm (`ensure_translation_packs`, so also `warmup()`)
  reported every pair ready: it checked `bool(translate("test"))`, and a
  missing model returns the input unchanged. It now checks the status
  (C7.1, CORE-32).
- Book language (LangMap) came from the first chunks joined — title and
  legal pages — and fast_langdetect read only their first 80 characters.
  Now: up to 24 Content chunks spread over the book, each read whole,
  majority vote with a 60% share, else `unknown` (C4.5, CORE-65). Applies
  at the next index build; the current index is unchanged.
- Ingest: the Jev matter judge read the PyMuPDF document from two worker
  threads (PyMuPDF is not thread-safe); boundary page texts are now read
  in the calling thread and the judge gets strings (C4.3, CORE-60).
- Matter scan ranges no longer overlap on books shorter than 2×cap, so no
  page is judged twice (C4.4, CORE-61).
- Concurrent cold requests (the server's worker threads) loaded the
  encoder and each MarianMT pair once per thread: loaders are now
  single-flight per key (`ragout._cache.KeyedCache`); a failed load is
  not cached and retries (C3.3, CORE-24/77).
- The BM25 cache keyed `sourcebooks=None` (all books) and `[]` (no book)
  alike, so an empty book filter could get the all-books pool in hybrid
  search after an unfiltered query — breaking honest empties. Keys now
  keep them apart; the cache is bounded (32 filters) (C3.3, CORE-54).
- No tqdm progress bar on the query encoder (it printed per request).
- Hybrid search: BM25 docs with score 0 no longer get RRF votes; with
  partial signal the zero tail used to fill the BM25 top-`depth` in
  insertion order (C6.1, CORE-33). Golden set unchanged (pipeline SAME 35).
- `per_book_search` with a single book in scope dropped `content_only`.
  Fan-out and per-book searches now forward one `retrieve.Filter`
  (domain, books, content_only) to every inner search (C6.3, CORE-13).
- Index manifest stores book paths relative to the data dir, so a moved
  or containerised data dir keeps working (legacy layouts still load).

## [0.3.0] — 2026-10-25

Streaming answers for the server's `/v1/ask/stream`.

### Added
- `LLMProvider.stream()`; Gemini (`generate_content_stream`) and Groq
  (`stream=True`) stream answer chunks. Custom providers get a default
  that yields `complete()` as one chunk.
- `llm.answer_stream()` (same prompt as `answer()`, via the new shared
  `build_answer_prompts()`), `pipeline.generate_stream()`.
- `ragout.api`: `StreamMeta` / `StreamToken` / `StreamDone` events and
  `RagEngine.ask_stream()`. Domain, key and retrieval errors raise before
  the iterator is returned; provider failures raise `ProviderError` while
  iterating; closing the iterator early closes the provider stream.

### Changed
- Provider network timeouts: 60 s for Gemini (previously none) and Groq;
  Groq retries at most once.

## [0.2.0] — 2026-10-25

The core becomes a domain-agnostic library that a server can run
in-process. Task ids refer to TZ v2; audit ids to its section 3.

### Breaking
- **Web server removed from the core** (`ragout.server`, `ragout.chatlog`,
  `templates/chat.html`). HTTP lives in `ragout-server`; `v0.1.0` is the
  last core with the in-core server.
- **Consumers import `ragout.api`** — `RagEngine` (`search`, `ask`,
  `list_domains`, `status`), frozen Pydantic DTOs and typed errors with
  codes (`UNKNOWN_DOMAIN`, `INDEX_NOT_READY`, `RETRIEVAL_ERROR`,
  `MISSING_API_KEY`, `PROVIDER_ERROR`).
- **API keys are per request**: `ragout.credentials.Credentials`;
  `GeminiProvider/GroqProvider(api_key=...)`, `llm.make_provider(name,
  creds)`; Jev functions take `api_key`. The library never reads keys from
  `os.environ` and never loads `.env` (only the CLIs do).
- **Domains are adapters** (ADR-0002): prompts, judge criteria, keep-words,
  languages and page markers live in `ragout.adapters.dnd5e`. Retrieval
  functions no longer default to `system="dnd-5e"`; an unnamed domain
  resolves to `RAGOUT_DOMAIN` or the only registered adapter, else errors.
- **CLIs**: `python -m ragout.ingest PDF --source-id ID [--domain ...]
  [--out ...]` (it used to overwrite `srd51.jsonl` for every PDF);
  `python -m ragout.index` requires paths; `ask.py` / `ragout.retrieve`
  take `--domain` (`--system` still accepted).
- A missing index manifest is an error ("build the index first") instead
  of silently searching `srd51.jsonl`.

### Added
- `ragout.settings.Settings`: absolute paths and models from `RAGOUT_*`
  (`RAGOUT_DATA_DIR`, `RAGOUT_EMBEDDING_MODEL`, `RAGOUT_DECISION_LOG`,
  `RAGOUT_HF_OFFLINE`, `RAGOUT_DOMAIN`); the core works from any cwd.
- `ragout.domain`: `DomainAdapter`, `GroundingPolicy`, adapter registry
  via the `ragout.adapters` entry point; a toy test domain and a CI guard
  against domain vocabulary in core code.
- Eval harness: `--mode pipeline` (production path, oracle intent, $0) as
  default, exit codes (1 regression/error, 2 baseline from another index),
  index-fingerprinted baselines, stable golden ids `g001…g041`; approved
  baselines `pipeline/scoped` and `pipeline/all` (SRD-only index:
  PASS 19 / FAIL 16 / SKIP 6).
- CI workflow (`test`: compile + unittest offline with an empty HF cache;
  `secrets`: gitleaks).
- From `fix/known-issues` (shipped in this release): running-header and
  hyphen cleanup, scanned-PDF guard, user's book-script terms carried
  through translation, intent/query-language debug fields.

### Fixed
- Import side effects: `load_dotenv()` and `HF_HUB_OFFLINE=1` at import
  (a server inherited the core's keys) — CORE-02.
- Index manifest stored cwd-relative book paths — CORE-45.
- Golden entry g017 could never pass (book ids as needles) — CORE-49.

### Changed
- `.gitignore` covers all of `data/` and `.env.*`.
- Branching: `development` = build/test, `main` = production; releases are
  cut from `development`.

## [0.1.0] — 2026-10-21

First tagged state: D&D RAG with the in-core FastAPI/htmx web server.
