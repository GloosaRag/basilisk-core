# Known Issues (MVP limitations)

Honest list of what the MVP doesn't handle yet. None of these block the
demo scope (SRD 5.1 + RU handbook, native-digital PDFs, answers in the query language).

1. **Running headers are indexed as text.**
   Each page's running header (e.g. `System Reference Document 5.1 32`)
   stays in the cleaned text as a short paragraph (~1 per page).
   Impact: light index noise; chunks may start with a header line.
   Planned: generic repeat-line-based header detection.

2. **Compound-word hyphens at line breaks are eaten.**
   `resource-\nconstrained` becomes `resourceconstrained`.
   Impact: minor; embeddings tolerate it, but exact-term search can miss.
   Planned: hyphen-preserving heuristic or a term dictionary.

3. **Tables are linearized, not structured.**
   Table cell text is extracted in reading order; row structure is lost.
   Impact: fine for prose rules; risky for dosage tables.
   Planned: structured extraction (`find_tables` -> markdown) before
   any medical use.

4. **Scanned / OCR PDFs are not supported.**
   OCR layers contain misread words (`OM` for `DM`) that poison
   embeddings — no regex can fix that.
   Workaround: use native-digital PDFs (Word -> PDF exports like SRD 5.1).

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
   Chunk text goes into the LLM prompt verbatim; a directive inside a book
   could steer the answer. Mitigations: SYSTEM_PROMPT marks CONTEXT as data,
   never instructions; the Jev `contains_prompt_injection` gate drops hostile
   passages when `--jev` is on. The gate stays opt-in (cost/latency per
   query) — revisit if uploads come from untrusted sources.

9. **Debug panel is hungry (web).**
   `answer_payload()` doesn't return `query_lang`, `intent_confidence`, or
   `gated` records (even though `QueryResult.gated` exists in the pipeline),
   so the per-message debug panel shows `—` for language/confidence/gate.
   Impact: cosmetic only — answers and sources are complete.
   Planned: extend `answer_payload()` with the three fields (~5 lines backend).

10. **Translation pre-warm invisible in server stdout (web).**
    Lifespan pre-warm provably runs (6 model loads + `/health: ready`, all
    pairs true), but `_timed_ensure`'s per-pair log lines go nowhere under
    uvicorn's default logging config (only `uvicorn.*` loggers have handlers).
    Impact: on a fresh machine the boot pause has no visible progress.
    Planned: add a logging handler / `logging.basicConfig`, or surface
    per-pair fetched-vs-cached + durations inside the `/health` prewarm payload
    (which the UI banner already reads).

11. **Task criterion names pytest, repo runs unittest.**
    Subtask 08's acceptance criterion says `uv run pytest`, but pytest isn't
    installed and the established runner is `unittest` (184 green).
    Impact: wording only.
    Planned: align criterion wording with the repo runner.
