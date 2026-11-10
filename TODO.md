# TODO (shared roadmap — committed; personal scratch stays out of git)

Living list of concrete project steps. Format: `Status | Task`.
Statuses: `TODO` / `DOING` / `DONE`.
Non-critical backlog that affects usage lives in `KNOWN_ISSUES.md`.
Architecture ideas live in `ARCHITECTURE.md`.

---

## Done: Step 2 — ingest ✅

- `DONE` | `clean_block` / `clean_page_blocks` (unicode quirks, bullets)
- `DONE` | `parse_pdf()` -> JSONL (SRD 2688, RU 2157 chunks)
- `DONE` | `chunk_text()` via langchain (800/120) + `_glue_headings`
  (heading rides with its entry — Fireball+8d6 proven together)
- `DONE` | Jev matter scan -> `page_type` tags in chunk metadata
  (SKIP_MATTER hardcode deleted)

## Done: Step 3 — index ✅

- `DONE` | `build_index()` (persistent Chroma, cosine, idempotent,
  single or multi-book + manifest)
- `DONE` | Encoder A/B measured: e5-small shipped (MiniLM regressed grapple,
  potion scored 0/5); `load_encoder()` switch + `query:` prefix rule
- `DONE` | HNSW params fixed explicit (construction 200 / M 32 / search 100)
  after measured ANN blindness on defaults — then superseded: serving is
  now exact numpy cosine (deterministic by construction), HNSW params
  vestigial. Ritual retired with the traversal it guarded.

## Done: Step 4 — retrieve ✅

- `DONE` | `search()` + `hybrid_search()` (BM25+RRF) + `per_book_search()`
  (round-robin across books) + `--hybrid/--vec/--per-book` flags
- `DONE` | BM25 zero-signal guard (Cyrillic-only queries poisoned RRF 7/7->0/7)
- `DONE` | golden_qa 5/5 in top-5 via hybrid

## Done: Step 5 — llm ✅

- `DONE` | `GeminiProvider` (google-genai SDK) + `GroqProvider`, temperature=0
- `DONE` | Multilingual answers (EN prompts, fastText language ID,
  explicit per-query instruction — indirection failed live: EN->ES twice)
- `DONE` | `Sources: [book, p.N]` from metadata; honest `Not found` fallback

## Done: Jev gate pilot ✅ (ARCHITECTURE.md §2)

- `DONE` | `decide.py`: 4 Noul questions + THRESHOLDS + route() + DecisionLog
- `DONE` | 35 calls / 7 queries: zero false drops, distractors cut on 4/5
- `DONE` | `--jev` in ask.py; conflict branch logged, not yet prompted

## Done: eval dataset ✅ (27 entries)

- `DONE` | golden_qa 5 -> 27: EN twins of the originals, RU book
  (procedural/factual/list), negatives EN+RU, false-premise EN,
  EN/RU lists (min_recall), garbage, cross_book

## Done: eval dataset v2 ✅ (41 entries, 2026-10-14)

- `DONE` | golden_qa 27 -> 41: translit x2 (фаєрбол, довгий відпочинок —
  FAIL-documenting transliteration gap), opportunity/advantage/short-rest,
  Magic Missile, spell DC (k=15), classes EN/RU lists (EN 6/12 min 5,
  RU 12/12 min 8, Warlock=Колдун), 2 false-premise (conflict-block eval),
  HEARTS + Blood Hunter negatives; all needles verified by retrieval probes
- `DONE` | Two-regime harness: `--scope scoped|all` (isolation vs
  full-context), `wrong_book` diagnostic (verdict-neutral), per-combo
  baselines in one file; universal findings: UA races 0.67->0.00 wb=0.93,
  EN fireball-false FAIL->PASS (pool helps)
- `DONE` | End summary (PASS/FAIL/SKIP, success % over decided,
  SAME/BETTER/REGRESSION/new) + `--quiet` (summary only);
  scoped 27/8/6 = 77.1%, all 28/7/6 = 80.0%

## Done: P2 retrieval harness ✅ (`evals/run.py` + `baseline.json`)

- `DONE` | One manual command, no LLM calls ($0): needles hit/rank,
  min_recall (lists), need_sources (cross-book), junk count (page_type!),
  per-category table + SAME/BETTER/REGRESSION vs baseline. Exit 0 always
  (human reads; gate-ready later). Old-5 entries gained needles/lang
  (additive fields only).
- `DONE` | Encoder cached per process (was: full 7s model reload per query —
  harness ran 17× loads; now once). Same fix speeds every multi-query path.
- `DONE` | cross_book entry carries need_sources (harness supports it).

## Done: book scoping (NotebookLM-style) ✅

- `DONE` | `--books` in ask.py (comma-separated or `all`, default all);
  `sourcebooks` filter in search/hybrid/per-book + BM25 pool; empty filter
  (`[]`/unknown book) = honest empty, never silent-all (fixed ZeroDivisionError
  on empty BM25 pool found by the unknown-book probe)
- `DONE` | Per-entry `sourcebooks` in evals (SRD/RU entries scoped, garbage +
  cross_book unscoped); run.py passes scope + shows it; mode-keyed baseline

## Done: query translation fan-out ✅ (ARCHITECTURE.md §5)

- `DONE` | Direct MarianMT (Helsinki-NLP opus-mt, all 6 ordered uk/ru/en
  pairs, local CPU, no pivot) behind `Translator` protocol
  (`src/basilisk/translate.py`); unknown pair/model failure -> raw query,
  never raises; `torch.no_grad` + truncation cap
- `DONE` | `fanout_search()` in retrieve.py: books -> distinct LangMap langs,
  equal width split (`sum(k)==width`, Jev cost never grows), round-robin
  merge; Jev gate + answer prompt keep the raw query
- `DONE` | `LangMap`: per-book lang via fast_langdetect at index
  (`meta.json` + chunk `lang` metadata); numpy<2 pinned (fasttext breaks
  on numpy 2); fasttext+sentencepiece+transformers declared, Argos removed
- `DONE` | Translation models cached on the HF Hub shelf. Correction
  (2026-10-25): auto-download never worked (import-time HF_HUB_OFFLINE=1,
  audit CORE-32); downloads now need `BASILISK_HF_OFFLINE=0`; explicit
  `models pull` = TZ task C7.1
- `DONE` | Measured: UA cleric recall 0/4 -> 4/4 (p.105 #2 + p.107 #4);
  golden_qa parity (no regression); prompt softened (skip silently +
  total count): UA cleric 4/4 clean, RU classes 12/12
- `DONE` | Killed: Argos (pivot garbage), NLLB-CT2 primary (worse domain
  terms: жертве/гонки), EasyNMT wrapper (dead model server)

## Done: ANN revisit — cause found, numpy stays ✅ (ARCHITECTURE.md §4)

- `DONE` | Read-only probe `scratch/ann_probe.py` (+ `--deep`): Chroma
  `query()` vs numpy ground truth, same embedding + same where, 9 queries
  (5 golden + 2 clerics + 2 race lists)
- `DONE` | Translation fixed the cross-language slice (both clerics 10/10,
  zero blind chunks); blindness persists same-language (grapple 2/10,
  fireball 4/10, absent even from ANN top-50)
- `DONE` | Cause: ANN approximate ranking pushes exact-top-10 to ranks
  50-200 (n200 rescues all, with/without where); where-filter innocent
  (nofilter_n50 identical), entry-point innocent (graph reaches everything)
- `DONE` | Decision logged (decisions-log 2026-10-20): keep numpy;
  over-fetch n~200 + exact rerank deferred to 10-50x corpus growth

## Done: known-issues pass ✅ (2026-10-21, KNOWN_ISSUES.md)

- `DONE` | #1 running headers/footers stripped (`running_line_keys`:
  margin band + repeat share); SRD footer 401/403 pages -> 0
- `DONE` | #2 compound hyphens kept (Word `-\xad‐‑` run -> `-`, junk in
  754 chunks -> 0; `hyphen_vocab` for lone ASCII `-` at breaks)
- `DONE` | #4 scanned/OCR-layer PDFs refused (`ScannedPdfError`,
  `--allow-scanned`) — guard kept; selective OCR added 2026-11-01, below
- `DONE` | #9 debug panel fields (`query_lang`, `intent_confidence`,
  `gate_summary`) · #10 pre-warm logs + `/health` per-pair details ·
  #11 closed (criterion lived outside the repo)
- `DONE` | #12 `carry_terms`: user's book-script term survives translation
  (UA `(grapple)` query: Grappling back in top-3) · #13 rule-based matter
  scan without a Typesafe key
- `DONE` | Measured, not shipped: #3 `find_tables` on SRD (header-only or
  word-split tables)
- Evals: fanout 19/16/6 before and after (zero verdict changes); hyb
  20 -> 18 PASS (two UA raw-query Fireball entries at rank 5-6 behind the
  cleaned `Necklace of Fireballs` chunk) — baseline NOT rewritten; 184 ->
  225 unit tests

## Done: TZ v2 Ф1 core, round 1 ✅ (2026-10-25, CHANGELOG [Unreleased])

- `DONE` | C6.5 one Hit shape (store metadata in hybrid) · C6.6 fan-out
  refill · C6.7 stopword policy per domain (D&D measured `all`)
- `DONE` | C7.3 translation service (greedy default, int8 opt-in: x86
  output differs) · C7.4 language registry from adapters + acronym carry
- `DONE` | C8.1 robust gate (per-passage isolation, deadline, status,
  STRICT fail-closed) · C8.2 intent only with a judge key
- `DONE` | C9.2 provider v2 (usage, options, client reuse) · C9.3
  structured citations · C9.4 context budget (whole passages) · C9.6
  grounding policy (refusal without a call)
- `DONE` | C10.2 diagnostics · C10.3 cancellation + deadlines
- `DONE` | C11.6 eval metrics/slices/negatives/datasets · C11.7 answer
  harness L1 (cache empty until answers are recorded — paid, manual)
- `DONE` | C4.9 text profile from the adapter · D1.6 settings schema +
  disclaimer
- Evals: pipeline scoped/all SAME 37 BETTER 2 REGRESSION 0 (PASS 24/39
  with retrieval-level negatives); 373 -> 539 unit tests

## Doing: notebooks and own sources — core (MVP, 2026-10-27)

- `DONE` | Notebook isolation in the store (A4.3) · documents without a
  rebuild (A4.2) · `ingest_document` as a library (A2.1) ·
  `RagEngine.ingest/list_documents/delete_document` (A10.1) — ADR-0007
- `DONE` | SRD 5.1 eval (2026-10-27): pipeline scoped and all SAME 37
  BETTER 2 REGRESSION 0 (PASS 24/39, same as before). Live smoke with the
  real models: 3-page PDF ingested in 7.5 s (29 chunks), a UA query finds
  it in its notebook only; delete restores the 2643-chunk library
- `DONE` | basilisk-server: Postgres, accounts, notebooks, uploads + arq
  worker, conversations on these calls (frontend waits for the new design)
- `DONE` | Conversation history (A7.4): follow-up rewrite for retrieval,
  last turns in the answer prompt; empty history = unchanged prompt

## Done: selective OCR for image-only pages ✅ (2026-11-01, P02.M02.S02.T01 / #55)

- `DONE` | `text` pages keep the old path; hidden OCR layers are reused
  and never re-OCR'd; `empty` pages are skipped; only `image` pages are
  OCR candidates when the optional `ocr` extra + seeded eslav model exist
- `DONE` | Sandboxed child (`python -I -m basilisk.ocr_sandbox`), rlimits,
  no network/writes, per-page deadline; page/DPI/pixel/time/CPU/RAM
  budgets via `BASILISK_OCR_*`; no engine -> old `ScannedPdfError` guard
- `TODO` | Real OCR quality run (seed models + a real scan) and server pin
  bump; T02 / #56 and T03 / #57 are the follow-ups below

## Next

- `DONE` | P03.M04.S01.T01 (#30): SRD-only recorded answer fixture
  (`evals/answer_baseline.json`) + deterministic offline L1 replay keyed by
  prompt/context; first run is honestly FAIL (citation 0.739, refusals 0.833,
  corrections 0.200). Server #73–79 are closed, so #31–33 are unblocked.
- `DONE` | P03.M04.S01.T02 (#31): edition/class/acceptance matrix and
  `evals/gate.py` reporting retrieval, answer structural and access safety
  separately (answer support is `NOT RUN`: L2 report-only, T03). First SRD-only gate:
  retrieval PASS, access safety 6/6 PASS, answer structural FAIL
  (citation 0.739, acceptance 0.778). No aggregate hides the failed class.
- `DONE` | P03.M04.S01.T03 (#32): L2 calibration harness and a 27-claim
  sample (supported 21, unsupported 3, ambiguous 3), reviewed
  by owner delegation. Agreement 0.852, kappa 0.571, macro recall 0.556,
  prompt `claim-verifier-v1:cae919a73a`. L2 is report-only: the stronger
  gate requires 50/5 labels or agreement > majority+0.10, agreement ≥0.85,
  kappa ≥0.6, macro recall ≥0.75 and unsupported/ambiguous recall ≥0.5.
  The judge never emits `unsupported` on this sample. Deterministic gates
  are unchanged.
- `DONE` | P03.M04.S01.T04 (#33): privacy-safe shadow policy/store with
  consent + anonymization validation, separate budget, 0600 artifacts outside
  the repo, retention, manual triage that never writes the golden set, and
  source-deletion cleanup wired before `delete_document`/`revoke_source`.
  Server traffic/consent capture remains separate.
- `DONE` | P03.M04.S02.T01 (#34): contract regression evidence — 1286 core
  tests, 153 focused contract tests, 39 server RagCore/OpenAPI tests, SRD
  gate. Answer quality remains a known-red, non-contract metric.
- `DONE` | P03.M04.S02.T02 (#35): public `basilisk.api` contract docs
  (DTO/compatibility/index migration/degraded/settings) and no-secret
  search/ask examples with smoke tests.
- `DONE` | P03.M04.S02.T03 (#36): `v0.8.0-rc.6` release (wheel/sdist +
  SHA-256) and server PR #281 pinning the tag/commit. Full server suite
  green; rc.5 rollback verified; `/v1`/OpenAPI unchanged.

- `DONE` | P03.M03.S02.T03: generated versioned source guide API, original
  references/source-metadata topics, explicit absence, current read/policy/
  version guards on generation and bounded scoped cache. Actual CPU E5/API
  smoke passes; local Flan uncited output honestly unavailable. No summary
  injected into search/ask evidence, backend/UI integration remains separate.

- `DONE` | P03.M03.S02.T02: separate generated context, exact source/scope/
  version binding, raw-only citation view; actual local2643-chunk experiment
  PASS25->27 but SAME31/BETTER7/REGRESSION3. Keep production disabled;
  prompt/budgets/privacy and comparison retained, no serving pointer created.

- `DONE` | P03.M03.S02.T01: explicit validated embedding protocol/revision,
  revision-keyed CPU encoder, guarded incremental/replay/reader identities.
  Actual2643-row e5-base shadow gains1PASS but loses UK recall and costs3x
  encode p95; retain e5-small. Fresh-process API primary/shadow/primary
  readback proves retained-profile rollback without book upload.

- `DONE` | P03.M03.S01.T03: explicit protected-mode checkpoint, versioned
  chunk replay, same-effective-corpus cutover/rollback with expected-version
  fencing, checksums/source groups and required current ledger. Actual SRD
  E5 replay and three core-process SIGKILL/rollback/lock verification pass.

- `DONE` | P03.M03.S01.T02: selected format2 adapter upsert/delete/search/
  lexical/count contracts; scoped count and deep metadata copies protect
  store/cache provenance. Exact serving retained, no ANN. Local protected
  replay/multiprocess cutover is verified in T03; deployment remains separate.

- `DONE` | P03.M03.S01.T01: measured current exact, historical ChromaExact,
  Qdrant and pgvector on identical scoped E5 corpus; ADR-0009 selects sole
  format2 ExactStore. No automatic server-store/ANN migration; adapter
  contracts and multiprocess replay remain T02/T03.

- `DONE` | P03.M01.S02.T03: two explicit edition/version targets with
  separate scoped evidence sets, actual version/chunk locators and unknown
  rule-correspondence marker; shared budget and current-policy guards.
- `DONE` | P03.M01.S02.T02: finite related-query plan with one shared
  candidate/text/token/deadline budget, inherited scope/edition/source filters,
  per-subquery evidence and once-only in-process replay state. No agent loop.
- `DONE` | P03.M01.S02.T01: opt-in bounded RerankProvider/CrossEncoder worker
  after scoped exact/RRF retrieval, measured needle recall/nDCG, p95, RAM/cost.
  Candidate remains off by default due cold-worker latency; core-only order
  follows the owner's recorded exception, backend/global phase stays separate.
- `DONE` | P03.M01.S01.T03: preserve conflict-track evidence in a separate
  prompt block with shared scope/canonical guards, balanced whole-passage
  budget/citation packing. Fanout/RRF/negative-query invariants retained.
  Accepted under the owner's 2026-10-31 core-only ordering exception.
- `DONE` | P03.M01.S01.T02: PassageGate port, existing Jev wrapper,
  explicit no-op/local threshold adapters and bounded timeout/capability policy.
  Accepted under the owner's 2026-10-31 core-only ordering exception.
- `DONE` | P03.M01.S01.T01: core implementation of conjunctive visibility,
  version, edition and date filters; pre-ranking views/cache identities and
  post-stage guards. Accepted under the owner's 2026-10-31 core-only ordering
  exception; global P02.GATE/backend acceptance remains separate.
- `DONE` | P02.M03.S02.T03: durable scoped revocation epochs, pre-queue source
  leases and shared writer publication guard; live ACL rechecks for answers,
  streams, brief/owner review; derivative validation and exact scoped citation
  lookup. Backend lease/callback/DB publication wiring required before pin upgrade.
- `DONE` | P02.M03.S02.T02: immutable licensed public publication namespaces;
  explicit publisher authorization; workspace-bound private ids/dedup and
  pre-ranking views/cache identity; unchanged existing result wire fields.
- `DONE` | P02.M03.S02.T01: versioned local suspicion signals at ingest/index
  and query time; STRICT quarantine before judge/generation/stream/brief;
  separate default-denied, owner-authorized scoped read-only inspection.
  Finite heuristics are not proof of safety; no backend route/UI or clearing
  workflow is implied by the core facade.
- `DONE` | P02.M03.S01.T03: explicit authority policy and scoped RagEngine
  facade; trusted version-bound claims, local priority, conflict/unknown,
  optional domain validity dates and complete evidence budgets. P06 still
  owns approval lifecycle, semantic rule extraction and action verdicts.
- `DONE` | P02.M02.S01.T01 (server #52): common ParsedDocument and
  PDF/DOCX/HTML/TXT/MD adapters; core format opt-in, exact pageless offsets
  and ordinary/streamed line citations. Backend upload integration follows
  separately in P02.M02.S01.T02.
- `DONE` | P02.M03.S01.T01: explicit RulesetRef, source metadata, edition
  pre-filtering for vector/hybrid/per-book/fan-out, isolated lexical caches,
  explicit comparison and no-generation refusal for empty rules evidence.
  Legacy/general retrieval is preserved; existing sources need verified
  metadata before they participate in rules mode.

- `TODO` | T02 / #56 — OCR provenance + quality: mark chunks `ocr=true`,
  record engine/version and per-line confidence, surface quality in UI /
  Rules QA; no chunk-schema change until the contract is agreed
- `TODO` | T03 / #57 — OCR benchmark + hardening: page/time/CPU/RAM
  benchmark (including `max_side_len` 2000 vs 3000), malformed-PDF fault
  tests, quota/reservation, crash-resume without duplicate chunks
- `TODO` | Decide on `evals/baseline.json` after the ingest cleanup (hyb
  Fireball UA entries) — maintainer call, see KNOWN_ISSUES #14
- `DONE` | P02.M03.S01.T02: immutable versioned per-adapter glossary,
  protected MT, lexical expansion and public term lookup; golden terminology
  seed uk/ru/en. Expanded vocabulary (legacy D1.4: >=300 reviewed terms)
  remains a separate content-review backlog, not a claim about this seed.
- `TODO` | Needs the maintainer's OK (re-index / baseline): C4.8 document
  stream chunking, C4.10 e5 `passage:` A/B, D1.3 SRD 5.2 + editions,
  D1.5 golden set v2, int8 golden run on x86

- `TODO` | Query-time `page_type` filtering (explicit `--content-only` flag;
  measured mixed — junk->0 but list recall 6/9->4/9, so NOT the default;
  revisit when list recall is fixed by other means)
- `TODO` | Stopwords follow-up: shipped stopwordsiso+keep-list, harness
  verdict neutral — keep on ~zero cost/risk, kill criterion stays armed
- `MOVED` | **Step 6 — Web site** — out of the core since 2026-10-21:
  backend in `basilisk-server`, UI in `basilisk-client` (ADR-0001). The core
  only guarantees `basilisk.api.RagEngine` as their entry point.
- `DONE` | **Step 7 — Answer harness L1** — `evals/answers.py` now replays a
  versioned SRD-only fixture offline (`evals/answer_baseline.json`), with
  `answer_needles` / `correction_needles` and prompt/context stale detection.
  First recorded run is FAIL on the unchanged TZ §1.4 thresholds; per-class
  gates are T02 (#31).
- `TODO` | **Step 8 — Sampled shadow L1** — background queue (never blocks
  the reply; BackgroundTasks/RQ like uploads); cheap L1 on wide sample,
  failures triaged by human into golden_qa (closes the flywheel:
  shadow finds → golden guards)
- `TODO` | **Step 9 — Jev-judge L2 pilot, gated on agreement** — semantic
  checks (supported?/complete list?/honest compare?) only if offline
  agreement with L1 is high; then sampled shadow L2 (5–10%, cost-capped)
- `TODO` | Jev pre-router: intent-only shipped (`detect_intent()` + k/path/
  prompt wiring, out_of_scope OFF); system stays explicit, language stays
  fasttext — full multi-question bundling still future

## Backlog (after MVP)

- Answer-harness correction checks (false-premise retrieval evals DONE:
  5 entries 2026-10-14; conflict prompt block implemented in P03 preparation,
  hosted answer-quality baseline still separate)
- Front-matter UI report on upload (what the scan skipped/tagged)
- Chroma -> Qdrant evaluation (only if scale demands it)
- ANN over-fetch + exact rerank (n~200 -> top-k) when corpus grows 10-50x
  (fix direction measured 2026-10-20; gate = exact-vs-served ritual)
- Second system adapter (Cyberpunk RED / Medical with STRICT grounding)
