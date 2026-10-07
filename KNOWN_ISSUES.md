# Known Issues (MVP limitations)

Honest list of what the MVP doesn't handle yet. None of these block the
demo scope (SRD 5.1, native-digital PDFs, Ukrainian answers).

1. **Running headers are indexed as text.**
   Each page's running header (e.g. `System Reference Document 5.1 32`)
   stays in the cleaned text as a short paragraph (~1 per page).
   Impact: light index noise; chunks may start with a header line.
   Planned: generic header detection (repeat-line based, no manual
   per-document patterns — those don't scale to user uploads).

2. **Compound-word hyphens at line breaks are eaten.**
   `resource-\nconstrained` becomes `resourceconstrained`.
   Impact: minor; embeddings tolerate it, but exact-term search can miss.
   Planned: hyphen-preserving heuristic or a term dictionary
   (matters more for the future Medical Adapter).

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

6. **Answers in Ukrainian only.**
   By design (EN books -> UA answers). Other output languages are out
   of MVP scope.
