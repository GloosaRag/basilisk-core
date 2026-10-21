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

## Done: query translation fan-out ✅ (ARCHITECTURE.md §6)

- `DONE` | Direct MarianMT (Helsinki-NLP opus-mt, all 6 ordered uk/ru/en
  pairs, local CPU, no pivot) behind `Translator` protocol
  (`src/ragout/translate.py`); unknown pair/model failure -> raw query,
  never raises; `torch.no_grad` + truncation cap
- `DONE` | `fanout_search()` in retrieve.py: books -> distinct LangMap langs,
  equal width split (`sum(k)==width`, Jev cost never grows), round-robin
  merge; Jev gate + answer prompt keep the raw query
- `DONE` | `LangMap`: per-book lang via fast_langdetect at index
  (`meta.json` + chunk `lang` metadata); numpy<2 pinned (fasttext breaks
  on numpy 2); fasttext+sentencepiece+transformers declared, Argos removed
- `DONE` | Translation models auto-download at index time
  (`ensure_translation_packs` pre-warm, `local_files_only=False`
  overriding embedding `HF_HUB_OFFLINE=1`) + on first query; HF Hub cache
  is the persistent shelf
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
  `--allow-scanned`)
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

## Next

- `TODO` | Decide on `evals/baseline.json` after the ingest cleanup (hyb
  Fireball UA entries) — maintainer call, see KNOWN_ISSUES #14
- `TODO` | Term glossary per adapter for translation (KNOWN_ISSUES #12)

- `TODO` | Query-time `page_type` filtering (explicit `--content-only` flag;
  measured mixed — junk->0 but list recall 6/9->4/9, so NOT the default;
  revisit when list recall is fixed by other means)
- `TODO` | Stopwords follow-up: shipped stopwordsiso+keep-list, harness
  verdict neutral — keep on ~zero cost/risk, kill criterion stays armed
- `TODO` | **Step 6 — Web site (FastAPI + htmx/Alpine.js)** — real website, not Streamlit demo
  - `TODO` | 6.1 FastAPI backend (`src/ragout/server.py`):
    - `TODO` | Translation model pre-warm at server startup:
      `ensure_translation_packs()` from LangMap (same call as build_index),
      log fetched-vs-cached per pair so the UI can show download status;
      first query must never stall 40-60s mid-request on a fresh machine
    - `TODO` | SSE endpoint `/chat/stream` for token-by-token streaming (perceived speed)
    - `TODO` | REST endpoint `/chat` for non-streaming fallback
    - `TODO` | `/search` endpoint for debugging retrieved chunks (mirrors retrieve.py CLI)
    - `TODO` | `/health` endpoint for monitoring
    - `TODO` | Reuse `retrieve.py`, `llm.py`, `decide.py` unchanged — settings via request body
    - `TODO` | Request model: query, system, k, provider, books, jev, no_intent, content_only, api_keys (optional override)
    - `TODO` | CORS middleware for frontend
    - `TODO` | Entry point: `uv run python -m ragout.server` + `ragout-server` script
  - `TODO` | 6.2 htmx/Alpine.js frontend (`templates/chat.html` single template):
    - `TODO` | Chat UI with streaming bubbles (Alpine.js state + SSE EventSource)
    - `TODO` | Sidebar: system picker [dnd-5e], k slider, provider [gemini/groq]
    - `TODO` | API key inputs (gemini/groq/typesafe) stored in localStorage (user BYOK)
    - `TODO` | Book scope selector (comma-separated or "all", default all)
    - `TODO` | Jev gate toggle, intent routing toggle, content-only filter
    - `TODO` | "Show retrieved chunks" expander per message (htmx swap from /search)
    - `TODO` | Loading skeletons/spinners during streaming (incl. translation
      model download status from the startup pre-warm log)
    - `TODO` | Primary-language setting (sidebar dropdown, default auto):
      drives translation pairs as (user_lang <-> book_lang) instead of the
      fixed uk/ru/en query set; auto = today's detector path
  - `TODO` | 6.3 Configuration:
    - `TODO` | `.env.example` with GEMINI_API_KEY, GROQ_API_KEY, TYPESAFE_API_KEY
    - `TODO` | Frontend prefers localStorage keys; falls back to server .env
    - `TODO` | pyproject.toml: add fastapi, uvicorn, jinja2, python-multipart
  - `TODO` | 6.4 Chat log artifact (JSONL: query → chunks → answer →
    sources → latency, one line per chat; same format feeds the UI debug
    panel AND the answer harness; human promotes mined queries to golden,
    never auto-add)
  - `TODO` | 6.5 Debug panel fields: show wrong_book, junk, detected
    language, intent + gate decisions per message (harness metrics reuse)
- `TODO` | **Step 7 — Answer harness L1 (deterministic, $0)** — against the
  shared core fn (serves CLI + server): answer-language match (fasttext),
  needles-in-answer, honest `Sources:`, abstain contains refusal,
  false-premise contains correction; answer cache so reruns stay $0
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

- FastAPI + SSE migration (replace `app.py`, reuse core untouched)
- Conflict evidence block in prompt (false-premise retrieval evals DONE:
  5 entries 2026-10-14; prompt block + answer-harness correction check
  still TODO)
- Front-matter UI report on upload (what the scan skipped/tagged)
- Chroma -> Qdrant evaluation (only if scale demands it)
- ANN over-fetch + exact rerank (n~200 -> top-k) when corpus grows 10-50x
  (fix direction measured 2026-10-20; gate = exact-vs-served ritual)
- Second system adapter (Cyberpunk RED / Medical with STRICT grounding)
