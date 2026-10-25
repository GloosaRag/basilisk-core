# ADR-0004: Index builds served from memory (no Chroma on queries)

- **Status:** Accepted (2026-10-25), shipped in core 0.4.0
- **Date:** 2026-10-25
- **Deciders:** product owner, core maintainers
- **Related:** TZ v2 C5.1–C5.4, C4.7; audit CORE-30, CORE-31, CORE-36,
  CORE-57, CORE-59, CORE-67, CORE-73; ARCHITECTURE.md §4

## Context

Serving was already exact numpy cosine (ANN went blind three times,
ARCHITECTURE §4), but every query fetched all filtered vectors from
Chroma page by page — p50 123 ms / p95 155 ms at 2,643 chunks, linear in
corpus size — and BM25 re-read the book JSONLs. A rebuild dropped and
recreated the collection in place: a crash left no index. Chroma's four
advisories (2026) were all in its HTTP server, which we never ran, but
they shipped in the server image.

## Decision

- An index build is a snapshot: `vectors.npy` (float32, unit rows) +
  `chunks.jsonl` (`id`, `text`, `metadata`) under
  `<data>/index/builds/<build_id>/`.
- `meta.json` (manifest format 2: `build`, `model`, `dim`, `books`,
  `count`, `languages`, `adapters`) names the live build and is replaced
  atomically (temp file + `os.replace`) after the new build loads.
- `store.ExactStore` loads a build once per process: filters are boolean
  masks, exact cosine top-k, the BM25 pool comes from the same rows.
- An index from another encoder or an older format raises
  `IndexFormatError` -> `INDEX_NOT_READY`, never serves.
- Chunk ids are content-stable (schema 2, `make_chunk_id`): document
  bytes + page + start + text.
- `ragout index --migrate` converts a format-1 (Chroma) index reusing its
  vectors; `chromadb` is only the optional `migrate` extra.

## Alternatives

- Keep Chroma as the store: slower per query, a large dependency for what
  is a key-value file; in-place rebuilds stay unsafe.
- Qdrant / LanceDB: unnecessary at thousands of chunks; revisit with ANN
  (only behind the exact-vs-served check) when the corpus grows 10–50x.

## Consequences

- p50 1.7 ms / p95 4–5 ms per search at 10k x 384 (synthetic).
- A failed build leaves the previous index serving; the previous build is
  kept one round (rollback = point `meta.json` back).
- Migration and the schema-2 re-ingest kept the golden set identical
  (pipeline SAME 35, fingerprint unchanged).
- The whole index lives in RAM: fine to ~10^6 chunks x 384 dims (~1.5 GB);
  beyond that, memory-map `vectors.npy` or move to an ANN store.
