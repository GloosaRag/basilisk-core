# Known Issues (MVP limitations)

Honest list of what the MVP doesn't handle yet. None of these block the
demo scope (SRD 5.1 + RU handbook, native-digital PDFs, answers in the query language).
Numbers are stable: fixed issues stay listed (marked **fixed**) so references
from commits and docs keep pointing at the right entry.

1. **Running headers are indexed as text (fixed 2026-10-21).**
   `running_line_keys()` drops blocks that sit in the top/bottom 8% of the
   page AND repeat (digits ignored) on >= 10% of pages (min 3). SRD 5.1:
   the `System Reference Document 5.1 N` footer on 401/403 pages -> 0
   chunks; stat-block repeats (`Actions`, `STR DEX …`) sit in the body
   and are kept. Detection failure -> nothing stripped (old behavior).

2. **Compound-word hyphens at line breaks are eaten (fixed 2026-10-21).**
   SRD exports compound hyphens as the run `-\xad‐‑`; stripping only the
   soft hyphen left `-‐‑` junk in 754 chunks and split `self-‐‑ expression`.
   Now any run with a visible hyphen becomes one `-` (no space at a break);
   a lone soft hyphen still glues (`обла\xad\nдают`); a lone ASCII `-` at a
   break keeps the hyphen when the same pair appears mid-line elsewhere in
   the book (`hyphen_vocab`), otherwise glues as before.

3. **Tables are linearized, not structured.**
   Table cell text is extracted in reading order; row structure is lost
   (rows stay contiguous: `Plate 1,500 gp 18 Str 15 Disadvantage 65 lb.`,
   but column headers are not attached).
   Measured 2026-10-21: PyMuPDF `find_tables()` is unusable on SRD 5.1 —
   `lines` strategy returns header-only 1-row tables (`Light Armor|Col2…`),
   `text` strategy cuts words across columns (`Heavy Ar|mor`); 696 "tables"
   on 87 pages, 36s per book. Not shipped.
   Measured 2026-10-30: the Docling layout model (opt-in `--parser
   docling`) keeps the same rows contiguous but regresses 4 golden entries
   at 25× time and 58× memory; it is not the default
   (`docs/reports/parser-docling-vs-pymupdf.md`). Column headers stay
   unattached with either parser.

4. **Scanned / OCR PDFs: selective OCR, no quality proof yet (partial,
   2026-11-01).**
   Ingest classifies every page as `text`, `ocr` (hidden OCR layer),
   `image` or `empty`. With the optional `ocr` extra installed and an
   engine injected (`RagEngine.ingest` builds one when
   `BASILISK_OCR_ENABLED=1`), only `image` pages are OCRed. `text` pages
   keep the old extraction path; pages whose text already sits in a
   hidden OCR layer are reused and never re-OCR'd (no duplicate text);
   `empty` pages are skipped. Without an engine the old guard is
   unchanged: more than half of the non-blank pages being scans/OCR
   layers raises `ScannedPdfError` (`--allow-scanned` overrides), and a
   mostly-hidden-OCR-layer PDF still needs `allow_scanned`.
   Residual limits: no real OCR quality run yet — rapidocr is not
   installed in dev/CI and no model was seeded, so confidence and
   embedding impact are unmeasured. `BASILISK_OCR_MODEL_DIR` must hold
   the three wheel-bundled `.onnx` files plus the eslav recognizer for
   offline uk/ru/en; otherwise the child reports `OCR_UNAVAILABLE` and
   ingest degrades to the old refusal. `basilisk-server` does not use OCR
   yet (no core tag / pin bump). Provenance and quality signals
   (T02 / #56) and benchmark, quota and crash-resume (T03 / #57) remain
   open. Workaround for now: native-digital PDFs still give the best text.

5. **No user uploads yet (multi-book search itself works).**
   The index holds both bundled books and `--books` picks which to search,
   but there is no upload UI / per-session flow yet.

6. **List ("enumerate all") queries have low recall.**
   Answers spread across many sections (9 races = 9 distant chunks) don't
   fit top-k; hybrid BM25 can demote the right sections (the rare category
   word matches monster lore instead); the model may stop after the first
   matches without a list-ALL instruction.
   Impact: partial lists presented as complete.
   Planned: intent-driven pipeline (list intent -> vec-only, bigger k,
   list-ALL prompt — all three shipped); section breadcrumbs tried and
   killed (see ARCHITECTURE.md §4). Open: per-book depth, query understanding.

7. **Vector serving went blind under stock ANN settings (fixed).**
   Measured twice: exact numpy ranking put the right chunk at #0 (0.83),
   but HNSW serving missed it even in top-50 — deterministically, with
   byte-identical data (no NaN, unit norms, stored==fresh vectors).
   Fixed by replacing ANN traversal with exact numpy cosine in `search()`
   (ms at 5k vectors; Chroma kept as store + filter + persistence).
   The `hnsw:*` params at collection creation are now vestigial.
   Lesson kept: when serving looks wrong, first compare exact vs served
   ranking; data/code theories only after serving is exonerated.

8. **Retrieved text is untrusted input to the prompt (hardened, residual risk).**
   A directive inside a book could steer the answer. SYSTEM_PROMPT marks
   CONTEXT as data, never instructions; the optional Jev classifier is an
   additional signal. P02.M03.S02.T01 adds local EN/RU/UK suspicion reasons
   at ingest/index and rescans old hits. STRICT excludes suspicious evidence
   before judge/answer/stream/brief; LOOSE/STANDARD retain their existing
   behavior; typed signals are exposed through owner review. This finite
   heuristic has false positives (quoted security examples) and false
   negatives (unknown/obfuscated attacks). Absence of a signal does not imply
   trust, execution rights or safety. Page/block inheritance can quarantine
   benign neighboring chunks conservatively.
   Owner-authorized review is read-only, default-denied and scoped; actual
   principal verification and route/UI are owned by the backend. No override
   or manual clearing workflow is shipped. Since C9.3 a
   chunk can no longer forge CONTEXT structure: `[book, p.N]` headers and
   `---` separator lines inside passage text are neutralized (0 of 2,643
   SRD chunks change), and answer markers that match no carried passage
   are reported as `invalid_citations`.

   Public-corpus rollout (P02.M03.S02.T02): legacy library rows are local
   operator data until separately published with verified license evidence.
   Nonlocal library reads exclude them; callers must publish reviewed versions
   before switching the backend release pin. Legacy private rows preserve the
   existing notebook grant model; only new tenant uploads carry explicit
   workspace ownership. No ownership or license is guessed or migrated.

   Revocation rollout (P02.M03.S02.T03): synchronous legacy callers still
   supply trusted scope snapshots. Current external membership changes need
   Ports.access_authorizer; the backend must persist pre-queue SourceLease
   payloads and validate its own DB/blob READY/export transaction. Job calls
   without a saved lease/live callback fail closed. Core epochs prevent stale
   write resurrection and hidden citation lookup; they do not physically erase
   retained historical builds or stop an already-running native/model call.
   Already disclosed tokens/context cannot be recalled. No backend pin or
   worker integration is implied by this core-only change.

   Evidence filters (P03 preparation): legacy visibility remains unknown;
   explicit visibility constraints exclude it until reviewed metadata is
   supplied. Private metadata changes require revoke + fresh ingest/lease;
   public metadata changes need a new immutable publication version. The
   source metadata/policy ports are trusted service integration, not new HTTP
   upload flags. Mandatory policy failure never falls back to all sources.
   Rerank uses the same prefiltered canonical candidate boundary and stays
   opt-in. Global P02.GATE is still pending.

   PassageGate (P03 preparation): local threshold selection is not semantic
   evidence/security verification; no-op is explicitly off. Optional Jev remains
   optional for existing consumers, even with STRICT local screening. Services
   requiring semantic verification must set GatePolicy.require_verification;
   requests cannot override it. Adapter capability claims are trusted service
   integration, not a model/document assertion. Timed-out native work may finish
   but cannot return output, and retains its bounded slot until it exits.
   Extremely short stage budgets can hit the outer watchdog before partial
   Jev records are assembled; STANDARD then reports failed and uses its
   documented raw-evidence fallback, while required/STRICT verification denies.

   Conflict evidence (P03 preparation) preserves Jev conflict routes in a
   separate cited prompt block; this is not semantic contradiction discovery
   when the judge is off/down, or an authority verdict. Context budgets can
   still omit one side; the prompt reports incomplete comparison and citation
   resolution accepts only the excerpts actually packed. Hosted answer quality
   and semantic-judge calibration require their later measured baselines.

   Local reranking requires a reviewed pinned snapshot and POSIX process
   groups. CPU/safetensors/no-remote-code/offline execution runs in a disposable
   worker; its20ms RSS watchdog may overshoot between samples, so a deployment
   requiring a strict allocation ceiling must also use an OS/container limit.
   Cold process/model loading is included in measured latency and intentionally
   not hidden by an unbounded warm model cache. The evaluated mMARCO candidate
   stays off by default; private inference text is not sent to a hosted API.
   Arbitrary trusted RerankProvider implementations must honor the policy;
   capability/usage claims are not derived from document content.

   Decomposition replay is an explicit in-process handle, not a durable
   distributed workflow. The caller must keep the handle; a fresh handle is
   a new operation/budget. Completed and failed attempts are terminal, so replay
   never silently recharges/re-executes an old slot. Source/index/policy changes
   invalidate the handle conservatively, including unrelated index changes.
   Durable cross-worker/job retry transactions belong to backend integration.
   Planner token usage is a trusted adapter report; no hosted planner or free
   tool/agent loop is implemented. Plans reject URLs; ordinary search is intact.

   Two-target comparison returns retrieval evidence and selected/actual version
   labels, not an inferred semantic mapping between rules. Correspondence is
   unknown until domain-owned confirmed mapping exists. Legacy source hashes
   can be missing and are marked incomplete; no filename/language inference.
   The separate core comparison DTO needs backend/UI integration by consumers;
   this task does not change the deployed UI or existing HTTP request schema.

9. **Debug panel is hungry (web) (fixed 2026-10-21, moved).**
   The core side stays here: `QueryResult` carries `query_lang` and
   `intent_confidence` (`null` when the stage is off/failed). The HTTP side
   is ported: `basilisk-server` `/v1/search` and the stream's `meta` event
   return `query_lang`, `intent_confidence` and the gate counts.

10. **Translation pre-warm invisible in server stdout (web) (fixed
    2026-10-21, moved).** The fix (`configure_logging()` + `/health`
    `prewarm.details`) lived in the removed `server.py`. The core now
    reports it: `RagEngine.warmup()` -> `WarmupReport` with a per-pair
    status (no longer "ready" for a missing model, C7.1); exposing it in
    `basilisk-server` `/ready` is open there.

11. **Task criterion names pytest, repo runs unittest (closed).**
    The criterion lived in the maintainer's local `.opencode/` task files,
    not in the repo; the repo runner is `unittest` everywhere
    (`uv run python -m unittest discover -s tests`).

12. **Machine translation paraphrases domain terms (partially fixed 2026-10-21).**
    MarianMT turns rule terms into everyday words: `захоплення` ->
    `capture`/`excitement` (not `grapple`), `жерця` -> `priests` (not
    `cleric`). When the user writes the term in the book's script
    (`Як працює захоплення (grapple)?`), `carry_terms()` re-attaches it
    to the translation — the SRD Grappling page returns to the top-3 (was:
    Services / Profession / Legal pages). Without such a hint the
    paraphrase can still miss outside the small glossary seed. Since
    P02.M03.S01.T02, the standard translator protects known names around MT
    and expands lexical queries using versioned adapter vocabulary. Four
    concepts are covered; this is not a complete or officially translated
    rulebook dictionary. Injected Translators own their terminology policy.
    Term lookup explains vocabulary/source identity, not mechanical rules
    across editions. The current SRD-only corpus cannot measure the old
    RU-handbook cleric recall gap.

13. **Matter scan: rules by default, Jev only on request (2026-10-25).**
    A rule-based scan (`heuristic_page_type`) tags boundary pages
    (legal/imprint -> Title, placeholder -> Blank, page-number lines -> TOC,
    `term, 12` lines -> Index), Content unless evidence is strong. The Jev
    page classifier sends page text to TypeSafe, so it runs only with
    `ingest --jev-matter` (+ `TYPESAFE_API_KEY`); a key alone no longer
    triggers it (TZ C4.4). Rules are weaker than Jev on unusual front
    matter; tags only, nothing is deleted.

14. **Default eval mode does not measure the production path (fixed
    2026-10-25).** `evals/run.py` now defaults to `--mode pipeline`
    (`pipeline.retrieve()`: intent -> width -> fan-out with translation) with
    an oracle intent from the entry type, so it stays $0. Baselines carry an
    index fingerprint; one measured on another index is not compared
    (exit 2). Residual: the gate is off in evals (Jev calls cost money), and
    the stored `hyb/scoped` baseline predates fingerprints (measured with the
    RU book indexed) — rewriting it needs approval.

15. **int8 translation is opt-in and rides on a deprecated torch API
    (2026-10-25).** Its output depends on the CPU's quantized engine (the
    x86 CI eval moved one golden query down a rank; Apple M did not), so
    `BASILISK_TRANSLATE_INT8` defaults to 0 and the warm p95 stays 478 ms
    instead of 341 ms (criterion: 300). `torch.ao.quantization
    .quantize_dynamic` also moves to `torchao`: if a torch upgrade removes
    it, `_quantize` falls back to fp32 with a warning. Next: a golden run
    on x86 with int8, then `torchao`.

16. **One core configuration per process (by design, 2026-10-28).** Model
    loaders, the BM25 side-index and the live index build are cached per
    process (`settings.get_settings()`, ARCHITECTURE §1), so the core's
    `Settings` are process-wide: `RagEngine(settings=...)` configures the
    process and the last call wins; tests use `settings.override()`. Two
    `Settings` objects themselves are independent and frozen. A server that
    needs two data dirs runs two processes. (P01.M01.S01.T03)

17. **Domain unit labels are heuristic (P02.M01.S02.T02).** The adapter's
    patterns label PyMuPDF blocks.
    - A line the PDF cuts out of a paragraph can still pass as a heading
      (mostly table fragments); it then names the `section_path` section
      until the next heading.
    - A chunk spanning two units takes the label of the unit holding most of
      its text, so a short spell inside a neighbour's chunk has no chunk
      labelled with its own name.
    - Metadata only: labels never change ranking.

18. **Existing sources may have no verified rules edition.**
    `RulesetRef` selection excludes such chunks rather than assigning 2014
    or 2024 from a title, language or adapter. General document retrieval
    remains available without a ruleset; it is not a normative edition
    selection. Re-ingest with verified `--edition`, optionally
    `--content-revision` and `--rules-pack-version`. No automatic corpus
    migration, edition detection, rules-pack execution or fully structured
    comparison answer is part of P02.M03.S01.T01; comparison-answer semantics
    are a separate task (P03.M01.S02.T03).
    If two retrieved editions/revisions share the same source/page marker,
    citation resolution marks it invalid rather than attributing it to the
    first version. Unique version-aware comparison markers remain future work.

19. **Parser fidelity is bounded and format-specific (P02.M02.S01.T01).**
    DOCX parses the main UTF-8 WordprocessingML body and preserves headings
    and table rows/cells. Nested tables are flattened in order with an
    explicit warning; merged cells and unsupported structures are reported.
    Embedded images/objects are not OCRed or executed. Strict-namespace OOXML,
    headers/footers and full custom style inheritance are not resolved.
    Direct numbering/known list styles retain list kind; numId=0 disables it.
    Generated list labels remain unresolved with an explicit warning. Ignored
    numbering/style parts also produce conservative warnings, including for
    potentially inherited custom-style or heading numbering (docx-xml-2).
    Core re-ingest rebuilds older parser manifests once; existing backend
    READY Sources are not automatically requeued or migrated by a parser pin.
    HTML yields plain text, not HTML safe for arbitrary innerHTML rendering;
    dropped active content and flattened/incomplete tables produce warnings.
    TXT/Markdown require UTF-8 (an optional BOM is removed); offsets refer to
    decoded text. Unsupported encodings are errors, not silent replacements.
    Pageless citations use line ranges; several chunks on one very long line
    share that line locator, like several PDF chunks sharing one page.
    Backend upload integration and worker limits for new formats shipped
    separately in basilisk-server P02.M02.S01.T02; core exposes no HTTP path.

20. **Authority requires caller-confirmed metadata (P02.M03.S01.T03).**
    General search/ask explains documents; it makes no source-authority
    verdict. The explicit resolve_authority facade uses a trusted provider,
    exact authorized source/chunk versions and caller-canonical rule values.
    It cannot verify a DM identity or infer semantic contradiction from prose.
    Missing provider/confirmation/applicability/value yields UNKNOWN; equal
    rank incompatible values yield CONFLICT. Approval lifecycle, semantic
    extraction, cross-corpus orchestration and final action legality are P06
    backend responsibilities. Current facade scopes are library or one
    notebook, matching ExecutionContext; campaign policy can be mapped by its
    owning backend, never supplied as a wider arbitrary request scope.

21. **Vector-store scale and coordination are bounded (P03.M03.S01.T01).**
    ADR-0009 retains one format2 ExactStore after measured local alternatives.
    The benchmark covers read concurrency on one warm scoped pool, not
    concurrent writers, many ACL caches, independent hosts or target SaaS SLOs.
    Store/BM25 RAM repeats per process. Adapter contracts pass in
    P03.M03.S01.T02; local protected replay/atomic multiprocess cutover passes
    P03.M03.S01.T03. Independent-host/filesystem and production backup/SLO
    qualification remain separate. PostgreSQL18
    candidate results do not establish production PostgreSQL16 compatibility.

22. **Embedding qualification is corpus/profile specific (P03.M03.S02.T01).**
    The e5-base shadow improves EN but regresses one UK recall case and costs
    roughly3x raw encode p95; default e5-small remains. RU handbook is absent,
    so no RU quality claim. Historical document codec has no passage prefix;
    optimized model-card codec was not tested. Legacy primary revision stays
    unknown; a new pinned profile needs full re-encoding, never relabeling.
    Rollback selects a retained data root with process restart/quiescence;
    changing global data roots while operations are active is unsupported.
    CPU inference is now explicit. Earlier replay timings are not a CPU
    baseline. RSS includes constructor/build/cache allocations, not capacity.

23. **Generated retrieval context is disabled (P03.M03.S02.T02).**
    The local topic-only shadow increases aggregate PASS25->27 but worsens
    g005/g018 first rank and g036 recall12/12->7/12. Three metric regressions
    block production enabling. Raw citation text stays canonical and generated
    context is not evidence. One SRD corpus/small local generator, absent RU
    handbook, sequential cache effects and cooperative offline generation
    limits do not establish broader quality, hosted parity or production SLO.

24. **Source guides verify references, not factual support (P03.M03.S02.T03).**
    Generated summary is a navigation aid only. A valid marker does not prove
    entailment or per-claim coverage; source guides never become ask/search
    evidence. Unknown source versions or insufficient text cannot produce a
    guide. Topics use existing source section metadata and may be absent.
    No implicit provider/credential/spend route: missing configuration returns
    explicit absence. Local Flan smoke generated uncited output and correctly
    remained unavailable. Custom providers must honor token/time contracts;
    native SDK limits do not forcibly preempt arbitrary Python. Persistent
    backend storage, HTTP/UI integration and hosted quality remain separate.
