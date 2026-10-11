# Known Issues (MVP limitations)

Honest list of what the MVP doesn't handle yet. None of these block the
demo scope (SRD 5.1, native-digital PDFs, answers in the query language).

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

5. **Single-book scope, no uploads yet.**
   Only the bundled SRD 5.1 is indexed; per-session user uploads are
   designed but not implemented.

6. **List ("enumerate all") queries have low recall.**
   Answers spread across many sections (9 races = 9 distant chunks) don't
   fit top-k; hybrid BM25 can demote the right sections (the rare category
   word matches monster lore instead); the model may stop after the first
   matches without a list-ALL instruction.
   Impact: partial lists presented as complete.
   Planned: intent-driven pipeline (list intent -> vec-only, bigger k,
   list-ALL prompt); section breadcrumbs at ingest.

7. **Vector serving can go blind while vectors stay perfect.**
   Measured twice: exact numpy ranking put the right chunk at #0 (0.83),
   but HNSW serving missed it even in top-50 — deterministically, with
   byte-identical data (no NaN, unit norms, stored==fresh vectors).
   Trigger unknown (suspects: default search scope + graph-entry luck
   across rebuilds); small query perturbations flip whole result sets.
   Impact: flagship queries silently return junk; looks like a data or
   ranking bug but isn't.
   Workaround in place: explicit HNSW params at creation
   (`construction_ef` 200, `M` 32, `search_ef` 100) + exact-vs-served
   ritual after EVERY index rebuild (compare served top-5 to numpy top-5;
   any mismatch blocks the build).
