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

## Amendment 2026-10-29 — manifest provenance (TZ P02.M01.S01.T02)

Format 2 stays. Every new manifest also carries an optional provenance
block: `manifest_schema` (1), `corpus_revision`, `content_hash`,
`chunk_ids` (the named build's row ids in order), `parser` (installed
PyMuPDF version + bbox convention), `chunker` (version/size/overlap),
`embedding` (model, dim, tokenizer, normalization, e5 query prefix),
`chunk_schema` and `index_manifest_id` (sha256 of the canonical config
JSON). `content_hash` is sha256 over each row as `id\x1ftext\x1e` in
build order; `corpus_revision` is the same over rows sorted by
`(id, text)` and deduplicated. Changing parser, chunker, model or chunk
schema changes `index_manifest_id`; changing content changes
`corpus_revision`/`content_hash`.

The write path is unchanged: a build is written to `builds/<id>` and
loaded back, `chunk_ids`/hashes are taken from the loaded rows, then
`meta.json` is replaced atomically. Old manifests without the block still
load. `open_store` rejects a manifest whose `chunk_ids` length disagrees
with the build, and caches the parsed manifest by `(path, mtime_ns)` so
the larger payload is not re-parsed per query. A query opens one store
and passes it to both the vector and BM25 halves (including fan-out and
per-book branches), so a concurrent rebuild cannot fuse two builds.

Consequences: `index_manifest_id` changes across environments when the
installed PyMuPDF version differs, even for byte-identical output — it is
a config id, not an output id. `chunk_ids` grows the manifest linearly
(~40 B/chunk); acceptable at the current thousands-of-chunks target, with
the parsed-manifest cache shielding the query path. Exact numpy serving,
ANN policy and chunking 800/120 are unchanged.

## Amendment 2026-10-29 — displayed-page bboxes (TZ P02.M01.S01.T03)

`BBOX_CONVENTION = "pdf_points_top_left"` keeps its value but is now
explicitly the **displayed page** frame: PDF points, top-left origin, y
down, after `page.rotation_matrix` (rotation and crop). PyMuPDF block
coordinates are unrotated and crop-relative; `page_blocks` maps each rect
through `page.rotation_matrix` before it reaches a chunk. Chunk text,
chunk IDs, page labels, `char_start`/`char_end` and the manifest are
unchanged. Non-rotated, non-cropped pages are byte-identical; a rotated
page indexed before this change keeps unrotated bboxes and needs a
re-ingest. Running header/footer margin math uses `page.cropbox.height`
(the unrotated frame) so rotated pages are classified correctly.
