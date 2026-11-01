"""Step 3 — Index: JSONL chunks -> embeddings -> an index build.

Model: Settings.embedding_model (multilingual: UA query finds EN text).
Encoder switch: load_encoder() -> (encode_docs, encode_queries);
both sides must share it. e5 models need the query prefix (E5_QUERY_PREFIX).
Storage: versioned builds under <data_dir>/index/builds/, activated by an
atomic manifest switch (store.py, TZ C5.2-C5.4). Indexes from before the
switch (Chroma, manifest format 1) convert with migrate_from_chroma().

Documents (TZ A4.2): add_document() / remove_document() write a new build
from the live one plus or minus one document — no other chunk is
re-encoded — and the manifest lists them under "documents". A full
rebuild (build_index) carries them over, so `basilisk index` never drops
an uploaded source. One writer at a time (_write_lock); readers never
wait, they serve the build the manifest names.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import cancel, lifecycle
from ._cache import KeyedCache
from .corpora import PublicCorpusSpec
from .embedding import EmbeddingSpec, encoder_runtime, encoder_scope, validate_manifest_embedding
from .settings import get_settings
from .snapshots import PROTECTED, base_manifest, seal_manifest, verify_files
from .store import (
    MANIFEST_FORMAT,
    IndexFormatError,
    Row,
    activate,
    load_build,
    prune_builds,
    read_manifest,
    write_build,
)
from .store import clear_cache as clear_store_cache

log = logging.getLogger(__name__)

COLLECTION_NAME = "basilisk"

# LangMap: book language ID for translation fan-out (Task query-translation-fanout).
# Offline local detector (fast_langdetect); never a network call.
UNKNOWN_LANG = "unknown"
# Book language (LangMap): chunks sampled across the whole book, one
# detection each, majority vote. A winner needs this share of the decided
# votes, else the book stays 'unknown' (fan-out then skips translation).
_LANG_SAMPLE_CHUNKS = 24
_LANG_MIN_SHARE = 0.6

# e5 protocol: queries carry a "query: " prefix, documents don't.
# Measured (2026-10): dropping the prefix costs top-1 hits on UA queries.
E5_QUERY_PREFIX = "query: "

# Manifest payload version (TZ P02.M01.S01.T02). MANIFEST_FORMAT stays 2:
# old builds stay readable, the new keys are additive.
MANIFEST_SCHEMA = 1


def load_chunks(jsonl_path: str | Path) -> list[dict]:
    """Read JSONL produced in Step 2."""
    import json

    rows = []
    with Path(jsonl_path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# model_name -> (encode_docs, encode_queries); single flight per model so
# concurrent cold requests load the weights once.
_ENCODERS: KeyedCache[tuple[str, str | None], tuple] = KeyedCache()


def sample_book_chunks(chunks: list[dict],
                       max_chunks: int = _LANG_SAMPLE_CHUNKS) -> list[str]:
    """Texts of up to max_chunks chunks spread evenly over the book. Pure.

    Content pages only when the book has any: the first chunks are title,
    imprint and legal pages, often in another language than the book
    (an English licence in a Russian handbook), and used to decide alone.
    """
    with_text = [c for c in chunks if c.get("text", "").strip()]
    content = [c for c in with_text
               if c.get("page_type", "Content") == "Content"]
    pool = content or with_text
    if len(pool) <= max_chunks:
        return [c["text"] for c in pool]
    step = len(pool) / max_chunks
    return [pool[int(i * step)]["text"] for i in range(max_chunks)]


def vote_language(labels: list[str],
                  min_share: float = _LANG_MIN_SHARE) -> str:
    """Majority language of per-chunk labels, or 'unknown'. Pure.

    'unknown' labels abstain; the winner needs min_share of the rest, so
    a genuinely mixed book is not forced into one language.
    """
    decided = [lang for lang in labels if lang != UNKNOWN_LANG]
    if not decided:
        return UNKNOWN_LANG
    top = max(set(decided), key=decided.count)
    return top if decided.count(top) / len(decided) >= min_share else UNKNOWN_LANG


def normalize_lang(code: str | None) -> str:
    """Lowercase ISO code; empty/invalid -> 'unknown'. Pure."""
    if not code or not isinstance(code, str):
        return UNKNOWN_LANG
    cleaned = code.strip().lower()
    return cleaned if cleaned else UNKNOWN_LANG


def detect_text_language(text: str, detect_fn) -> str:
    """Detect ISO lang via injected detect_fn; empty/exception -> 'unknown'.

    Pure given detect_fn (explicit dep for testability).
    """
    if not text or not text.strip():
        return UNKNOWN_LANG
    try:
        return normalize_lang(detect_fn(text))
    except Exception:
        return UNKNOWN_LANG


def _detect_full_text(text: str) -> str:
    """fast_langdetect on the whole text (offline 'lite' model).

    Its default config truncates input to the first 80 characters, so a
    chunk was judged by its first line; max_input_length=None reads it all.
    """
    from fast_langdetect import LangDetectConfig, detect

    config = LangDetectConfig(max_input_length=None, model="lite")
    return detect(text, model="lite", k=1, config=config)[0]["lang"]


def detect_book_language(chunks: list[dict], detect_fn=None) -> str:
    """Book language by majority vote over chunks sampled across the book
    (TZ C4.5, CORE-65). Fail-safe -> 'unknown'; never raises.

    detect_fn(text) -> ISO code is injectable for tests; the default is the
    offline fast_langdetect model on full chunk texts.
    """
    detect_fn = detect_fn or _detect_full_text
    labels = [detect_text_language(text, detect_fn)
              for text in sample_book_chunks(chunks)]
    return vote_language(labels)


def load_encoder(model_name: str | None = None):
    """Return (encode_docs, encode_queries) -> normalized np matrices.

    Sentence-transformers checkpoints (static model2vec encoders were
    unused since the e5-small choice and dropped: TZ C1.5).
    Single switch for index + query: both sides must share it, otherwise
    query and corpus live in different spaces and cosine is garbage.
    e5-family models need the query prefix on the query side only.
    Cached per process: model weights load once (~20s), not per query.
    Default model: Settings.embedding_model.
    """
    bound = encoder_runtime()
    settings = bound or get_settings()
    if bound is not None and model_name is not None and model_name != bound.embedding_model:
        raise IndexFormatError("encoder conflicts with the pinned retrieval profile")
    model_name = model_name or settings.embedding_model
    revision = settings.embedding_revision if model_name == settings.embedding_model else None
    def build():
        return _build_encoder(model_name, revision) if revision else _build_encoder(model_name)
    return _ENCODERS.get_or_create((model_name, revision), build)


def _build_encoder(model_name: str, revision: str | None = None) -> tuple:
    """Load one encoder (slow: model weights). Called once per model."""
    from sentence_transformers import SentenceTransformer

    # Offline-first (Settings.hf_offline): a missing model fails loudly
    # instead of silently downloading or hanging on rate limits. Passed per
    # call — the library never flips HF_HUB_OFFLINE for the whole process.
    config = encoder_runtime() or get_settings()
    if config.torch_threads is not None:
        import torch

        torch.set_num_threads(config.torch_threads)
    kwargs: dict[str, Any] = {"local_files_only": config.hf_offline}
    if revision is not None:
        if Path(model_name).exists():
            raise IndexFormatError("a pinned Hub model cannot resolve to a local model directory")
        kwargs["revision"] = revision
    m = SentenceTransformer(model_name, **kwargs)

    def encode_docs(texts):
        return m.encode(texts, batch_size=32, show_progress_bar=True,
                        normalize_embeddings=True, device="cpu")

    # Query side: no progress bar — a tqdm bar per request floods the
    # server's stderr and costs time on the hot path.
    def encode_query_texts(texts):
        return m.encode(texts, batch_size=32, show_progress_bar=False,
                        normalize_embeddings=True, device="cpu")

    if "e5" in model_name.lower():
        return (encode_docs, lambda texts: encode_query_texts(
            [E5_QUERY_PREFIX + t for t in texts]))
    return (encode_docs, encode_query_texts)


# Chunk schema build_index() requires (Step 2 contract). Validated per chunk
# so a malformed JSONL fails with file+index context, not a raw KeyError.
_REQUIRED_CHUNK_KEYS = ("text", "system", "sourcebook", "page")


def _normalize_jsonl_paths(jsonl_paths) -> list:
    """Single path -> [path]; empty list -> ValueError. Pure."""
    if isinstance(jsonl_paths, (str, Path)):
        return [jsonl_paths]
    paths = list(jsonl_paths)
    if not paths:
        raise ValueError(
            "build_index: jsonl_paths is empty — provide at least one "
            "JSONL chunk file (e.g. 'data/processed/book.jsonl')"
        )
    return paths


def _validate_chunk(chunk: dict, source, index: int) -> None:
    """Require text/system/sourcebook/page keys. Pure (raises ValueError)."""
    missing = [k for k in _REQUIRED_CHUNK_KEYS if k not in chunk]
    if missing:
        raise ValueError(
            f"build_index: chunk {index} in '{source}' is missing required "
            f"keys {missing} (required: {list(_REQUIRED_CHUNK_KEYS)}) — "
            "re-run Step 2 for this file"
        )


def _chunk_doc_id(chunk: dict, index: int) -> str:
    """The chunk's id: its stable schema-2 `chunk_id` (TZ C5.1), else the
    v1 per-file ordinal id. Pure."""
    return chunk.get("chunk_id") or f"{chunk['sourcebook']}-p{chunk['page']}-{index}"


# Chunk fields kept on each index row (citations, PDF highlights).
_ROW_EXTRA_KEYS = ("doc_id", "doc_sha256", "page_label", "char_start",
                   "char_end", "bbox", "title", "section_path",
                   "bbox_convention", "source_version", "parser_version",
                   "chunker_version", "edition", "unit_type",
                   "content_revision", "rules_pack_version", "line_start",
                   "line_end", "locator", "format", "visibility", "valid_from",
                   "valid_until", "ocr", "ocr_engine", "ocr_engine_version",
                   "ocr_confidence", "ocr_quality", "ocr_lines", "ocr_lang")


def manifest_book_path(path: str | Path, data_dir: Path) -> str:
    """How a book file is recorded in the manifest. Pure.

    Inside the data dir -> relative to it ("processed/x.jsonl"), so the
    whole data dir can move (another machine, a /data volume in Docker);
    outside -> absolute. Never cwd-relative (audit CORE-45).
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(data_dir.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    """float32 rows scaled to length 1 (cosine == dot). Pure."""
    m = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def _content_hash(rows: Sequence[Row]) -> str:
    """sha256 over each row in order as id + \\x1f + text + \\x1e. Pure."""
    h = hashlib.sha256()
    for row in rows:
        h.update(row.id.encode("utf-8"))
        h.update(b"\x1f")
        h.update(row.text.encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


def _corpus_revision(rows: Sequence[Row]) -> str:
    """sha256 of the rows sorted by (id, text), duplicates removed.

    Order and duplicate rows do not matter; any id or text change does. Pure.
    """
    h = hashlib.sha256()
    for chunk_id, text in sorted({(r.id, r.text) for r in rows}):
        h.update(chunk_id.encode("utf-8"))
        h.update(b"\x1f")
        h.update(text.encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


def _manifest_config(model: str, dim: int, revision: str | None = None) -> dict[str, Any]:
    """Parser/chunker/embedding config the manifest id is derived from. Pure.

    Lazy import: index is on the query path, so it must not pull in ingest's
    parser stack (pymupdf, langchain) until a build actually writes a manifest.
    """
    from .ingest import (
        BBOX_CONVENTION,
        CHUNK_OVERLAP,
        CHUNK_SCHEMA,
        CHUNK_SIZE,
        PARSER_VERSION,
        chunker_version,
    )
    from .ocr import (
        OCR_ENGINE,
        OCR_HIGH_LOW_SHARE,
        OCR_HIGH_MEAN,
        OCR_LANG,
        OCR_LOW_MEAN,
        OCR_LOW_SCORE,
        OCR_LOW_SHARE,
        OCR_MIN_CHARS,
        ocr_engine_version,
    )

    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "parser": {"version": PARSER_VERSION,
                   "bbox_convention": BBOX_CONVENTION},
        "chunker": {"version": chunker_version(CHUNK_SIZE, CHUNK_OVERLAP),
                    "size": CHUNK_SIZE, "overlap": CHUNK_OVERLAP},
        "embedding": EmbeddingSpec.for_model(model, dim, revision).model_dump(
            mode="json", exclude_none=True),
        # The OCR profile is part of the config id: a different engine,
        # language or quality policy must not reuse the old revision.
        "ocr": {"engine": OCR_ENGINE, "lang": OCR_LANG,
                "version": ocr_engine_version(), "dpi": 300,
                "low_score": OCR_LOW_SCORE, "low_mean": OCR_LOW_MEAN,
                "high_mean": OCR_HIGH_MEAN, "low_share": OCR_LOW_SHARE,
                "high_low_share": OCR_HIGH_LOW_SHARE,
                "min_chars": OCR_MIN_CHARS},
        "chunk_schema": CHUNK_SCHEMA,
    }


def _index_manifest_id(config: Mapping[str, Any]) -> str:
    """Deterministic id of one config (canonical JSON). Pure."""
    return hashlib.sha256(json.dumps(
        config, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")).hexdigest()


def _manifest(build_id: str, books: list[str], model: str, dim: int,
              count: int, languages: dict[str, str], source: str,
              documents: dict[str, dict] | None = None,
              rows: Sequence[Row] | None = None,
              embedding_revision: str | None = None) -> dict:
    """Index manifest, format 2 (store.MANIFEST_FORMAT). Pure.

    books / model / count keep their v1 meaning: the eval harness
    fingerprints them, so the same corpus keeps its baseline. documents:
    doc id -> {notebook, sha256, chunks, lang, added_at}, the sources
    added one by one (TZ A4.2); books stay the JSONL-built library.
    rows: the build's rows, in build order (TZ P02.M01.S01.T02); their ids
    become chunk_ids and the hashes cover id + text, default empty.
    """
    from .domain import list_adapters

    row_list = list(rows or [])
    config = _manifest_config(model, dim, embedding_revision)
    public_corpora = {d: e["public_spec"] for d, e in (documents or {}).items()
                      if e.get("public_spec") is not None}
    return {"format": MANIFEST_FORMAT, "build": build_id, "books": books,
            "model": model, "dim": dim, "count": count,
            "languages": languages,
            "documents": documents or {},
            **({"public_corpora": public_corpora} if public_corpora else {}),
            "adapters": {a.id: a.version for a in list_adapters()},
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": source,
            "manifest_schema": MANIFEST_SCHEMA,
            "corpus_revision": _corpus_revision(row_list),
            "content_hash": _content_hash(row_list),
            "chunk_ids": [r.id for r in row_list],
            "parser": config["parser"],
            "chunker": config["chunker"],
            "embedding": config["embedding"],
            "ocr": config["ocr"],
            "chunk_schema": config["chunk_schema"],
            "index_manifest_id": _index_manifest_id(config)}


def _activate_build(settings, rows: list, vectors: np.ndarray, books: list[str],
                    languages: dict[str, str], source: str,
                    documents: dict[str, dict] | None = None,
                    allow_empty: bool = False,
                    provenance: Mapping[str, Any] | None = None,
                    embedding_source: Mapping[str, Any] | None = None) -> str:
    """Write a new build, check it loads, then switch the manifest to it
    atomically; the previous build stays until the switch (TZ C5.4).
    allow_empty: removing the last document leaves a valid empty index.
    `vectors` must already be unit rows: callers normalize only what they
    encoded, so rows copied from the live build stay byte-identical
    (normalizing again drifted them by 1 ulp on every add/remove)."""
    if (settings.index_dir / PROTECTED).exists():
        lifecycle.read_state()  # Every protected writer requires current revocations.
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape[0] != len(rows) or (not rows and not allow_empty):
        raise ValueError(f"build_index: {vectors.shape[0]} vectors for "
                         f"{len(rows)} chunks")
    previous = None
    with contextlib.suppress(Exception):
        previous = read_manifest(settings.meta_path).get("build")
    build_id = write_build(settings.index_dir, rows, vectors)
    check = load_build(settings.index_dir, build_id)  # unreadable -> raises
    cancel.check("index")
    if len(check.rows) != len(rows):
        raise RuntimeError(
            f"build {build_id}: wrote {len(rows)} rows, loaded "
            f"{len(check.rows)} from disk")
    # Manifest over the rows read back from disk: it describes the build it
    # names, not the in-memory list that was written.
    manifest = _manifest(
        build_id, books, settings.embedding_model, check.dim, len(check.rows),
        languages, source, documents, rows=check.rows,
        embedding_revision=settings.embedding_revision)
    if provenance is not None:
        for field in ("parser", "chunker", "ocr", "chunk_schema",
                      "manifest_schema"):
            if field in provenance:
                manifest[field] = deepcopy(provenance[field])
            else:
                manifest.pop(field, None)
    if embedding_source is not None:
        validate_manifest_embedding(embedding_source)
        if embedding_source.get("dim", check.dim) != check.dim:
            raise IndexFormatError("retained vector dimension differs from original identity")
        manifest["model"] = embedding_source["model"]
        if embedding_source.get("embedding") is None:
            manifest.pop("embedding", None)  # Unknown legacy protocol stays unknown.
        else:
            manifest["embedding"] = deepcopy(embedding_source["embedding"])
    if provenance is not None or embedding_source is not None:
        manifest["index_manifest_id"] = _index_manifest_id({key: manifest.get(key) for key in
            ("manifest_schema", "parser", "chunker", "embedding", "ocr",
             "chunk_schema")})
    if (settings.index_dir / PROTECTED).exists():
        manifest = base_manifest(seal_manifest(settings.index_dir, manifest, check))
    activate(settings.meta_path, manifest)
    clear_store_cache()
    # Keep the previous build one round (rollback by editing meta.json).
    prune_builds(settings.index_dir,
                 keep=[b for b in (build_id, previous) if b])
    log.info("Indexed %d chunks -> build %s (%s)", len(rows), build_id,
             settings.index_dir)
    return build_id


def build_index(jsonl_paths: str | Path | list[str | Path]) -> str:
    """Encode chunks into a new index build and activate it. Returns the
    build id.

    Accepts one JSONL or a list (multi-book index). The manifest records
    every file and the book languages (LangMap). ids stay per-file
    deterministic (same scheme as before), so a rebuild of the same files
    yields the same addresses. A failure anywhere before the final switch
    leaves the previous index serving.
    """
    jsonl_paths = _normalize_jsonl_paths(jsonl_paths)
    settings = get_settings()
    # Encoding (slow) happens outside the write lock; carrying the
    # documents over and the switch happen inside it.
    # Multilingual encoder: UA query and EN chunk land in the same
    # neighborhood of the vector space, so no translation is needed.
    with encoder_scope(settings):
        encode_docs, _ = load_encoder(settings.embedding_model)
    rows: list[Row] = []
    all_embs = []
    seen_ids: set[str] = set()
    lang_map: dict[str, str] = {}
    for jp in jsonl_paths:
        chunks = load_chunks(jp)
        for n, c in enumerate(chunks):
            _validate_chunk(c, jp, n)
        # LangMap: one offline detection per book; exceptions -> 'unknown',
        # never breaks the build (fail-safe for translation fan-out).
        book_lang = detect_book_language(chunks)
        for sb in {c.get("sourcebook") for c in chunks if c.get("sourcebook")}:
            lang_map[sb] = book_lang
        all_embs.append(np.asarray(encode_docs([c["text"] for c in chunks])))
        for i, c in enumerate(chunks):
            doc_id = _chunk_doc_id(c, i)
            if doc_id in seen_ids:
                raise ValueError(
                    f"build_index: duplicate chunk id '{doc_id}' "
                    f"(file '{jp}', chunk {i}) — chunk ids must be unique "
                    "across all input files; check for a repeated input path "
                    "or overlapping sourcebook/page ranges"
                )
            seen_ids.add(doc_id)
            rows.append(Row(doc_id, c["text"], _row_metadata(c, book_lang)))
    vectors = _unit_rows(np.vstack(all_embs))
    log.info("Encoded %d chunks from %d book(s) -> matrix %s",
             len(rows), len(jsonl_paths), vectors.shape)
    with _write_lock(settings.index_dir):
        # A missing, unreadable or format-1 manifest is simply replaced (as
        # before); one that lists documents must hand them over or fail.
        manifest = None
        with contextlib.suppress(IndexFormatError):
            manifest, _ = _read_manifest_only(settings)
        documents = (dict(manifest.get("documents", {}))
                     if manifest and manifest.get("format") == MANIFEST_FORMAT
                     else {})
        if documents:
            verify_files(settings.index_dir, manifest)
            live = load_build(settings.index_dir, str(manifest["build"]))
            kept_rows, kept_vecs = _carry_documents(
                live, documents, manifest, settings, encode_docs,
                taken_ids=seen_ids,
                taken_books={r.metadata.get("sourcebook") for r in rows})
            rows += kept_rows
            vectors = np.vstack([vectors, kept_vecs])
            lang_map.update({d: e["lang"] for d, e in documents.items()})
        build_id = _activate_build(
            settings, rows, vectors,
            [manifest_book_path(p, settings.data_dir) for p in jsonl_paths],
            lang_map, source="encode", documents=documents)

    # MarianMT pre-warm: after the switch, so a model problem can never
    # affect the index; retrieval falls back to the raw query.
    try:
        ensure_translation_packs(lang_map)
    except Exception as exc:
        log.warning("translation model pre-warm skipped: %s", exc)
    return build_id


def _row_metadata(chunk: dict, book_lang: str,
                  notebook: str | None = None) -> dict:
    """Flat per-row metadata used by filters and hits. Pure.

    page_type defaults for JSONLs built before matter tagging; lang and
    language both hold the book's detected language (LangMap). acl_scope
    is the notebook or the shared library. notebook only when set: rows
    without it are the shared library (store.py).
    """
    from .screening import screening_metadata

    meta = {"system": chunk["system"], "sourcebook": chunk["sourcebook"],
            "page": chunk["page"],
            "page_type": chunk.get("page_type", "Content"),
            "lang": book_lang, "language": book_lang,
            "acl_scope": ("library" if notebook is None
                          else f"notebook:{notebook}")}
    meta.update({k: chunk[k] for k in _ROW_EXTRA_KEYS if k in chunk})
    # Metadata-only legacy callers have no text to classify. Actual hits
    # are always re-screened from their text before applying STRICT policy.
    if "text" in chunk:
        meta.update(screening_metadata(chunk["text"], metadata=chunk))
    if notebook is not None:
        meta["notebook"] = notebook
    return meta


# ------------------------------------------------- documents (TZ A4.2)
_WRITE_LOCK = threading.Lock()


@contextlib.contextmanager
def _write_lock(index_dir: Path) -> Iterator[None]:
    """One index writer at a time: threads of this process and other
    processes (API, worker, CLI) via flock on a lock file. Without it two
    concurrent adds both start from the same live build and the second
    switch silently drops the first document."""
    index_dir.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK, (index_dir / ".write.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _read_live(settings) -> tuple[dict[str, Any] | None, Any]:
    """(manifest, loaded build) of the live index; (None, None) when there
    is none yet. A format-1 manifest has no build to extend: migrate first."""
    if not settings.meta_path.exists():
        return None, None
    manifest = read_manifest(settings.meta_path)
    if manifest.get("format") != MANIFEST_FORMAT:
        raise IndexFormatError(
            f"index at {settings.meta_path} is format "
            f"{manifest.get('format', 1)}: run `basilisk index --migrate` first")
    verify_files(settings.index_dir, manifest)
    return manifest, load_build(settings.index_dir, str(manifest["build"]))


@dataclass(frozen=True)
class IndexedDocument:
    """One source in the live index, added by add_document()."""

    doc_id: str
    notebook: str | None
    sha256: str
    chunks: int
    lang: str
    # False: these bytes were already in the notebook; nothing was written.
    created: bool = True
    # Caller's description, kept in the manifest (add_document `info`).
    title: str | None = None
    domain: str | None = None
    pages: int | None = None
    warnings: tuple[str, ...] = ()
    # Provenance from ingest (P02.M01.S01.T01); None for old manifests.
    source_version: str | None = None
    parser_version: str | None = None
    chunker_version: str | None = None
    edition: str | None = None
    content_revision: str | None = None
    rules_pack_version: str | None = None
    format: str = "pdf"
    ocr_pages: int = 0
    ocr_low_quality_pages: int = 0
    access_revision: int = 0
    workspace: str | None = None
    visibility: str | None = None
    valid_from: str | None = None
    valid_until: str | None = None


# Manifest fields a caller may attach to a document (add_document info).
_DOCUMENT_INFO_KEYS = ("title", "domain", "pages", "warnings",
                       "source_version", "parser_version", "chunker_version",
                       "edition", "content_revision", "rules_pack_version", "format",
                       "ocr_pages", "ocr_low_quality_pages",
                       "visibility", "valid_from", "valid_until")


def _document(doc_id: str, entry: dict, created: bool = True) -> IndexedDocument:
    return IndexedDocument(doc_id=doc_id, notebook=entry.get("notebook"),
                           sha256=entry["sha256"], chunks=int(entry["chunks"]),
                           lang=entry["lang"], created=created,
                           title=entry.get("title"), domain=entry.get("domain"),
                           pages=entry.get("pages"),
                           warnings=tuple(entry.get("warnings", ())),
                           source_version=entry.get("source_version")
                           or entry.get("sha256"),
                           parser_version=entry.get("parser_version"),
                           chunker_version=entry.get("chunker_version"),
                           edition=entry.get("edition"),
                           content_revision=entry.get("content_revision"),
                           rules_pack_version=entry.get("rules_pack_version"),
                           format=entry.get("format", "pdf"),
                           ocr_pages=int(entry.get("ocr_pages", 0)),
                           ocr_low_quality_pages=int(
                               entry.get("ocr_low_quality_pages", 0)),
                           access_revision=int(entry.get("access_revision", 0)),
                           workspace=entry.get("workspace"), visibility=entry.get("visibility"),
                           valid_from=entry.get("valid_from"), valid_until=entry.get("valid_until"))


def _doc_identity(chunks: list[dict]) -> tuple[str, str]:
    """(doc id, sha256) every chunk of one document shares. Pure.

    The doc id is the chunks' sourcebook (retrieval scopes and cites by
    it), so a chunk whose doc_id differs from its sourcebook is refused.
    """
    if not chunks:
        raise ValueError("add_document: no chunks (nothing to index)")
    ids = {c.get("sourcebook") for c in chunks}
    ids |= {c["doc_id"] for c in chunks if "doc_id" in c}
    shas = {c.get("doc_sha256") for c in chunks}
    if len(ids) != 1 or None in ids or len(shas) != 1 or None in shas:
        raise ValueError(
            "add_document: chunks must share one sourcebook (= doc_id) and "
            f"one doc_sha256; got ids {sorted(map(str, ids))}, "
            f"{len(shas)} hashes")
    return str(ids.pop()), str(shas.pop())


def _same_bytes(documents: dict[str, dict], notebook: str | None,
                sha256: str, workspace: str | None = None,
                public_namespace: str | None = None) -> str | None:
    """Doc id already holding these bytes in this notebook, else None. Pure."""
    for doc_id, entry in documents.items():
        if entry.get("notebook") == notebook and entry.get("sha256") == sha256 \
                and entry.get("workspace") == workspace \
                and entry.get("public_namespace") == public_namespace:
            return doc_id
    return None


def _same_manifest(entry: Mapping[str, Any],
                   info: Mapping[str, Any] | None) -> bool:
    """Whether a stored document was made the way `info` describes: the
    same parser and chunker versions (P02.M01.S02.T03). A version missing
    on either side counts as the same — documents stored before
    provenance are not re-indexed en masse. Pure."""
    for key in ("parser_version", "chunker_version"):
        old, new = entry.get(key), (info or {}).get(key)
        if old is not None and new is not None and old != new:
            return False
    for key in ("domain", "edition", "content_revision", "rules_pack_version", "format",
                "visibility", "valid_from", "valid_until"):
        if key in (info or {}) and entry.get(key) != (info or {})[key]:
            return False
    return True


def _rows_of(live, doc_id: str, notebook: str | None) -> list[int]:
    """Row positions of one document in a loaded build."""
    return [i for i, r in enumerate(live.rows)
            if r.metadata.get("sourcebook") == doc_id
            and r.metadata.get("notebook") == notebook]


def _carry_documents(live, documents: dict[str, dict], manifest: dict,
                     settings, encode_docs, *, taken_ids: set[str],
                     taken_books: set) -> tuple[list[Row], np.ndarray]:
    """Rows and vectors of the added documents for a full rebuild. Their
    vectors are reused while the model is the same; after a model change
    the texts are encoded again (the old vectors live in another space)."""
    clash = sorted(set(documents) & taken_books)
    if clash:
        raise ValueError(f"build_index: books {clash} are also added "
                         "documents; remove them first")
    idx = [i for d, e in documents.items()
           for i in _rows_of(live, d, e.get("notebook"))]
    rows = [live.rows[i] for i in idx]
    dup = sorted({r.id for r in rows} & taken_ids)
    if dup:
        raise ValueError(f"build_index: chunk ids {dup[:3]} exist in both "
                         "the books and the added documents")
    try:
        protocol = validate_manifest_embedding(manifest)
        same_revision = (protocol.revision if protocol is not None else None) \
            == settings.embedding_revision
        reusable = manifest.get("model") == settings.embedding_model and same_revision
    except IndexFormatError:
        # A full rebuild can recover legacy embedding metadata from source
        # text, but must never reuse an ambiguous vector space.
        reusable = False
    if reusable:
        vectors = live.vectors[idx]
    else:
        vectors = _unit_rows(np.asarray(encode_docs([r.text for r in rows])))
    return rows, np.asarray(vectors, dtype=np.float32).reshape(len(rows), -1)


def add_document(chunks: list[dict], *, notebook: str | None,
                 info: Mapping[str, Any] | None = None,
                 workspace: str | None = None,
                 public_spec: PublicCorpusSpec | None = None,
                 expected_revision: int | None = None,
                 before_commit: Callable[[], None] | None = None) -> IndexedDocument:
    """Index one document's chunks into the live index as a new build.

    Idempotent by content and manifest: the same bytes (doc_sha256) in
    the same notebook, made by the same parser and chunker versions, return
    the existing document with created=False and write nothing; made by
    other versions, the document is rebuilt in place — its old rows go and
    the new ones come in the same build switch (P02.M01.S02.T03). A doc id
    must be unique in the whole index (its language
    and citations are keyed by it). `info` (title, domain, pages,
    warnings) is stored with the document for list_documents(). Only this document is encoded; a
    failure before the switch leaves the previous build serving.
    """
    doc_id, sha = _doc_identity(chunks)
    expected_revision = (lifecycle.revision(doc_id, notebook, workspace)
                         if expected_revision is None else expected_revision)

    def check_revision():
        lifecycle.require_revision(doc_id, notebook, workspace, expected_revision)
        if before_commit is not None:
            before_commit()

    check_revision()
    namespace = public_spec.namespace if public_spec is not None else None
    if public_spec is not None and (notebook is not None or workspace is not None
            or public_spec.source_id != doc_id or public_spec.source_sha256 != sha):
        raise ValueError("public publication identity or bytes do not match")

    def immutable(documents):
        entry = documents.get(doc_id)
        if entry is not None and entry.get("public_spec") is not None and (
                public_spec is None or entry["public_spec"] != public_spec.model_dump(mode="json")
                or entry.get("sha256") != sha or not _same_manifest(entry, info)):
            raise ValueError("public namespace is immutable; publish another version")

    def metadata_revision(documents):
        entry = documents.get(doc_id)
        if entry is not None and any(key in (info or {}) and entry.get(key) != (info or {})[key]
                for key in ("visibility", "valid_from", "valid_until")) \
                and expected_revision <= entry.get("access_revision", 0):
            raise lifecycle.SourceRevokedError(
                "evidence metadata changes require a fresh revocation epoch")

    for n, c in enumerate(chunks):
        _validate_chunk(c, doc_id, n)
    settings = get_settings()
    manifest, _ = _read_manifest_only(settings)
    if manifest and manifest.get("model") != settings.embedding_model:
        raise IndexFormatError(
            f"index built with {manifest.get('model')!r}, settings use "
            f"{settings.embedding_model!r}: rebuild before adding documents")
    if manifest is not None:
        validate_manifest_embedding(manifest, expected_model=settings.embedding_model,
                                    expected_revision=settings.embedding_revision)
    immutable(manifest.get("documents", {}) if manifest else {})
    metadata_revision(manifest.get("documents", {}) if manifest else {})
    known = _same_bytes(manifest.get("documents", {}), notebook, sha, workspace, namespace) \
        if manifest else None
    if known is not None and _same_manifest(manifest["documents"][known], info) \
            and manifest["documents"][known].get("access_revision", 0) == expected_revision:
        # cheap check before the slow encoding
        return _document(known, manifest["documents"][known], created=False)
    with encoder_scope(settings):
        encode_docs, _ = load_encoder(settings.embedding_model)
    lang = detect_book_language(chunks)
    vectors = _unit_rows(np.asarray(encode_docs([c["text"] for c in chunks])))
    cancel.check("index")
    rows = [Row(_chunk_doc_id(c, i), c["text"], _row_metadata(c, lang, notebook))
            for i, c in enumerate(chunks)]
    for row in rows:
        row.metadata["access_revision"] = expected_revision
        if workspace is not None:
            row.metadata["workspace"] = workspace
            row.metadata["corpus_namespace"] = f"private:{workspace}:{notebook}"
        if public_spec is not None:
            row.metadata.update({"public_namespace": namespace,
                "corpus_namespace": namespace,
                "license": public_spec.license.model_dump(mode="json")})
    with _write_lock(settings.index_dir):
        cancel.check("index")
        check_revision()
        manifest, live = _read_live(settings)
        if manifest is not None:
            validate_manifest_embedding(manifest, expected_model=settings.embedding_model,
                                        expected_revision=settings.embedding_revision)
        documents = dict(manifest.get("documents", {})) if manifest else {}
        immutable(documents)
        metadata_revision(documents)
        known = _same_bytes(documents, notebook, sha, workspace, namespace)
        if known is not None and _same_manifest(documents[known], info) \
                and documents[known].get("access_revision", 0) == expected_revision:
            # another writer added it meanwhile
            return _document(known, documents[known], created=False)
        keep = list(range(len(live.rows))) if live is not None else []
        languages = dict(manifest.get("languages", {})) if manifest else {}
        if known is not None and live is not None:  # rebuilt: old rows go
            drop = set(_rows_of(live, known, notebook))
            keep = [i for i in keep if i not in drop]
            del documents[known]
            languages.pop(known, None)
        old_rows = [live.rows[i] for i in keep] if live is not None else []
        if doc_id in documents or any(
                r.metadata.get("sourcebook") == doc_id for r in old_rows):
            raise ValueError(f"add_document: doc id {doc_id!r} is already "
                             "in the index; ids must be unique")
        ids = {r.id for r in old_rows}
        if len({r.id for r in rows}) != len(rows) or ids & {r.id for r in rows}:
            raise ValueError(f"add_document: duplicate chunk ids in {doc_id!r}")
        entry = {"notebook": notebook, "sha256": sha, "chunks": len(rows),
                 "access_revision": expected_revision,
                 "lang": lang,
                 "added_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if workspace is not None:
            entry["workspace"] = workspace
        if public_spec is not None:
            entry.update({"public_namespace": namespace,
                          "public_spec": public_spec.model_dump(mode="json")})
        entry.update({k: (list(v) if isinstance(v, tuple) else v)
                      for k, v in (info or {}).items()
                      if k in _DOCUMENT_INFO_KEYS})
        documents[doc_id] = entry
        all_vectors = (np.vstack([live.vectors[keep].reshape(len(keep), live.dim),
                                  vectors]) if live is not None else vectors)
        with lifecycle.publication_guard(check_revision):
            _activate_build(
                settings, [*old_rows, *rows], all_vectors,
                list(manifest.get("books", [])) if manifest else [],
                {**languages, doc_id: lang},
                source="replace-document" if known else "add-document",
                documents=documents)
    try:  # after the switch: a model problem never affects the index
        ensure_translation_packs({doc_id: lang})
    except Exception as exc:
        log.warning("translation model pre-warm skipped: %s", type(exc).__name__)
    return _document(doc_id, entry)


def _read_manifest_only(settings) -> tuple[dict[str, Any] | None, None]:
    """The live manifest without loading its build (fast pre-checks)."""
    if not settings.meta_path.exists():
        return None, None
    return read_manifest(settings.meta_path), None


def remove_document(doc_id: str, *, notebook: str | None,
                    workspace: str | None = None) -> bool:
    """Drop one added document from the live index (new build, nothing
    re-encoded). False when this notebook has no such document — another
    notebook's document or a JSONL library book is never touched."""
    settings = get_settings()
    with _write_lock(settings.index_dir):
        manifest, live = _read_live(settings)
        documents = dict(manifest.get("documents", {})) if manifest else {}
        entry = documents.get(doc_id)
        storage_workspace = (entry.get("workspace") if entry is not None
                             and entry.get("notebook") == notebook
                             and entry.get("workspace") in (None, workspace) else workspace)
        # A first upload may still be parsing/encoding and have no manifest
        # entry. Its queued lease must also be invalidated by deletion.
        if notebook is not None and (entry is None or (
                entry.get("notebook") == notebook and entry.get("workspace") in (None, workspace)
                and entry.get("public_spec") is None)):
            lifecycle.revoke_locked(doc_id, notebook, storage_workspace,
                                    include_legacy=entry is None)
        if live is None or entry is None or entry.get("notebook") != notebook \
                or entry.get("workspace") not in (None, workspace) \
                or entry.get("public_spec") is not None:
            return False
        drop = set(_rows_of(live, doc_id, notebook))
        keep = [i for i in range(len(live.rows)) if i not in drop]
        del documents[doc_id]
        languages = {b: v for b, v in manifest.get("languages", {}).items()
                     if b != doc_id}
        _activate_build(
            settings, [live.rows[i] for i in keep],
            live.vectors[keep].reshape(len(keep), live.dim),
            list(manifest.get("books", [])), languages,
            source="remove-document", documents=documents, allow_empty=True,
            provenance=manifest, embedding_source=manifest)
    return True


def list_documents(notebook: str | None, *,
                   workspace: str | None = None) -> list[IndexedDocument]:
    """Added documents of one notebook (None = the library's), in the
    order they were added. Reads the manifest only."""
    manifest, _ = _read_manifest_only(get_settings())
    if manifest is None:
        return []
    state = lifecycle.read_state()
    return [_document(d, e, created=False)
            for d, e in manifest.get("documents", {}).items()
            if e.get("notebook") == notebook and e.get("workspace") in (None, workspace)
            and lifecycle.visible({**e, "sourcebook": d}, state)]


def migrate_from_chroma() -> str:
    """Turn a format-1 index (Chroma collection + JSONL books) into a
    format-2 build without re-encoding: the stored vectors are reused, so
    retrieval results stay the same. Rows follow the JSONL order and keep
    their ids (the BM25 side always used that order). Needs `chromadb`
    (`uv sync --extra migrate`); nothing changes until the final switch.
    """
    settings = get_settings()
    if settings.embedding_revision is not None:
        raise IndexFormatError("legacy Chroma vectors cannot verify a pinned revision; rebuild")
    legacy = read_manifest(settings.meta_path)
    if legacy.get("format") == MANIFEST_FORMAT:
        raise ValueError("index is already format 2; nothing to migrate")
    if legacy.get("model") != settings.embedding_model:
        raise ValueError(f"legacy index model {legacy.get('model')!r} != "
                         f"settings {settings.embedding_model!r}")
    validate_manifest_embedding(legacy, expected_model=settings.embedding_model)
    import chromadb

    from .retrieve import resolve_book_path

    collection = chromadb.PersistentClient(
        path=str(settings.chroma_dir)).get_collection(COLLECTION_NAME)
    stored: dict[str, tuple] = {}
    offset = 0
    while True:
        got = collection.get(limit=5_000, offset=offset,
                             include=["embeddings", "metadatas", "documents"])
        if not got["ids"]:
            break
        for cid, emb, meta, doc in zip(got["ids"], got["embeddings"],
                                       got["metadatas"], got["documents"],
                                       strict=True):
            stored[cid] = (emb, meta, doc)
        offset += len(got["ids"])
    rows: list[Row] = []
    vectors = []
    for book in legacy.get("books", []):
        for i, c in enumerate(load_chunks(resolve_book_path(book, settings.data_dir))):
            cid = _chunk_doc_id(c, i)
            if cid not in stored:
                raise ValueError(f"migrate: chunk {cid} of {book} is not in "
                                 "the Chroma collection — rebuild instead")
            emb, meta, doc = stored.pop(cid)
            rows.append(Row(cid, doc, dict(meta)))
            vectors.append(emb)
    if stored:
        raise ValueError(f"migrate: {len(stored)} Chroma rows have no JSONL "
                         "chunk (index and books disagree) — rebuild instead")
    with _write_lock(settings.index_dir):
        if read_manifest(settings.meta_path) != legacy:
            raise IndexFormatError("legacy index changed before migration publication")
        return _activate_build(settings, rows, _unit_rows(np.asarray(vectors)),
                               list(legacy.get("books", [])),
                               dict(legacy.get("languages", {})),
                               source="migrate-chroma")


def pairs_for_book_lang(book_lang: str) -> list[tuple[str, str]]:
    """(book->query) + (query->book) pairs fan-out needs. Pure.

    Same-language pairs need no pack; 'unknown' books stay on the raw-query
    path (retrieval never mistranslates them), so they yield no pairs.
    """
    lang = normalize_lang(book_lang)
    if lang == UNKNOWN_LANG:
        return []
    return [(a, b) for q in _query_languages()
            for (a, b) in ((lang, q), (q, lang)) if a != b]


def _query_languages() -> tuple[str, ...]:
    """Query languages of every registered domain, in adapter order."""
    from .domain import list_adapters

    return tuple(dict.fromkeys(
        lang for a in list_adapters() for lang in a.query_languages))


def ensure_translation_packs(lang_map: dict[str, str],
                              ensure_fn=None) -> dict[tuple[str, str], bool]:
    """Pre-warm MarianMT models for every fan-out pair. Never raises.

    Returns {(src, tgt): usable}. Loads follow Settings.hf_offline (cache
    only by default; `basilisk models pull` fetches them). Each failure is
    only logged — the index build already succeeded, and retrieval falls
    back to the raw query. Injectable ensure_fn keeps
    tests offline.
    """
    from .translate import translate_result

    def _default_ensure(src: str, tgt: str) -> bool:
        # Status, not text: a missing model returns the input unchanged,
        # and bool("test") reported every pair as ready.
        return translate_result("test", src, tgt).translated

    ensure = ensure_fn or _default_ensure
    wanted: list[tuple[str, str]] = []
    for lang in dict.fromkeys(lang_map.values()):
        wanted.extend(pairs_for_book_lang(lang))
    outcomes: dict[tuple[str, str], bool] = {}
    for src, tgt in dict.fromkeys(wanted):
        try:
            ok = bool(ensure(src, tgt))
        except Exception as exc:
            log.warning("translation model pre-warm failed for %s->%s: %s",
                        src, tgt, exc)
            ok = False
        outcomes[(src, tgt)] = ok
        if ok:
            log.info("translation model ready: %s->%s", src, tgt)
        else:
            log.warning("translation model missing: %s->%s "
                        "(retrieval falls back to raw query)", src, tgt)
    return outcomes


if __name__ == "__main__":
    import sys

    # CLI only: .env -> process env (keys, BASILISK_*). The library itself
    # never loads .env, so an importing server never inherits these keys.
    from dotenv import load_dotenv

    load_dotenv()

    # Paths from argv (multi-book); no default book (ADR-0002).
    if not sys.argv[1:]:
        raise SystemExit("usage: python -m basilisk.index CHUNKS.jsonl "
                         "[MORE.jsonl ...]")
    build_index(sys.argv[1:])
