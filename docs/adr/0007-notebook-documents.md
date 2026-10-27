# ADR-0007: Notebooks and uploaded documents in the core index

- **Status:** Accepted (2026-10-27)
- **Date:** 2026-10-27
- **Deciders:** product owner, core maintainers
- **Related:** TZ v1 A2.1, A4.2, A4.3, A10.1 (backend B3/B4 build on it);
  ADR-0004 (index builds)

## Context

Phase 1 needs NotebookLM-style notebooks with the user's own sources.
The index held one shared library, filtered only by domain and
sourcebook. The only write path, `build_index`, re-encoded every book
and replaced the whole index, so one upload meant a full rebuild (and a
later `ragout index` would have wiped every upload). `RagEngine` had no
ingest or delete.

## Decision

- **Notebook lives in the core.** Every index row has a `notebook`
  (metadata). A row without it is the shared library, so existing builds
  serve unchanged with no re-index. `ExactStore.mask/search/lexical_pool/
  sourcebooks` take `notebook` as a keyword **with no default**: a store
  query cannot forget its scope. `None` = the library, never "every
  notebook". A notebook query sees only its own sources, not the library
  (an explicit `include_library` can come later).
- **Copy-on-write builds per document.** `index.add_document()` /
  `remove_document()` write a new build from the live one plus or minus
  one document: only the new chunks are encoded, live vectors are copied
  byte for byte (renormalizing them drifted 1 ulp per write). The
  manifest lists added documents under `documents`; `build_index` carries
  them over (re-encoding only after a model change). One writer at a
  time: thread lock + `flock` on `<index>/.write.lock`; readers never
  wait.
- **Identity.** A document is its sourcebook (`doc_id`). Upload ids are
  `doc-` + sha256(notebook, file sha256)[:20]: the same bytes in the same
  notebook keep one id (re-upload is a no-op, nothing parsed), another
  notebook gets another id; ids are unique index-wide. The same file in
  two notebooks is stored twice.
- **Facade.** `RagEngine.ingest(IngestRequest, bytes, progress=, cancel=)`
  (stages parsing -> embedding -> ready), `list_documents(notebook)`,
  `delete_document(notebook, doc_id)`; error codes `UNSUPPORTED_FORMAT`,
  `SCANNED_DOCUMENT`, `EMPTY_DOCUMENT`, `DOCUMENT_NOT_FOUND`,
  `INGEST_ERROR`. Uploads always name a notebook; the library is built by
  `ragout index` only. (Signatures since v0.7.0: the notebook comes
  from the call's `ExecutionContext`, see ADR-0008.)

## Alternatives

- **Core without notebooks; the server passes `sources=[...]`.** Simpler
  and dedups files across notebooks, but isolation would rest on every
  server call remembering the list. Rejected: the boundary belongs where
  the data is (TZ A4.3).
- **Mutable index (append to the live files).** No copy per write, but
  a crash mid-write corrupts the serving index; ADR-0004's atomic switch
  would be lost. Revisit with Qdrant (TZ A4.4) when the corpus grows.

## Consequences

- A write copies the whole build (vectors + rows). Fine for the MVP
  (thousands of chunks, a few MB); at 10-50x it is the trigger for a
  segmented store or Qdrant.
- One process-wide live build serves every notebook; BM25 pools are
  cached per notebook and build version.
- PDF only (DOCX/HTML/URL are TZ A2.5); OCR scans are refused unless
  `allow_scanned`.
