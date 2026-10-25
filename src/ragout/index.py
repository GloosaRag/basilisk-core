"""Step 3 — Index: JSONL chunks -> embeddings -> ChromaDB.

Model: Settings.embedding_model (multilingual: UA query finds EN text).
Encoder switch: load_encoder() -> (encode_docs, encode_queries);
both sides must share it. e5 models need the query prefix (E5_QUERY_PREFIX).
Storage: persistent Chroma in <data_dir>/index/chroma/, cosine space,
idempotent rebuild (delete + recreate COLLECTION_NAME).
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path

import numpy as np

from ._cache import KeyedCache
from .settings import get_settings

log = logging.getLogger(__name__)

COLLECTION_NAME = "ragout"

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
_ENCODERS: KeyedCache[str, tuple] = KeyedCache()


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

    Supports sentence-transformers and model2vec (minishlab/*) checkpoints.
    Single switch for index + query: both sides must share it, otherwise
    query and corpus live in different spaces and cosine is garbage.
    e5-family models need the query prefix on the query side only.
    Cached per process: model weights load once (~20s), not per query.
    Default model: Settings.embedding_model.
    """
    model_name = model_name or get_settings().embedding_model
    return _ENCODERS.get_or_create(model_name, lambda: _build_encoder(model_name))


def _build_encoder(model_name: str) -> tuple:
    """Load one encoder (slow: model weights). Called once per model."""
    if "minishlab" in model_name or "model2vec" in model_name:
        from model2vec import StaticModel

        m = StaticModel.from_pretrained(model_name)

        def encode(texts):
            v = np.asarray(m.encode(texts), dtype=np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        return (encode, encode)
    from sentence_transformers import SentenceTransformer

    # Offline-first (Settings.hf_offline): a missing model fails loudly
    # instead of silently downloading or hanging on rate limits. Passed per
    # call — the library never flips HF_HUB_OFFLINE for the whole process.
    m = SentenceTransformer(model_name,
                            local_files_only=get_settings().hf_offline)

    def encode_docs(texts):
        return m.encode(texts, batch_size=32, show_progress_bar=True,
                        normalize_embeddings=True)

    # Query side: no progress bar — a tqdm bar per request floods the
    # server's stderr and costs time on the hot path.
    def encode_query_texts(texts):
        return m.encode(texts, batch_size=32, show_progress_bar=False,
                        normalize_embeddings=True)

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
    """Deterministic per-file id (same scheme the BM25 side uses). Pure."""
    return f"{chunk['sourcebook']}-p{chunk['page']}-{index}"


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


def build_index(jsonl_paths: str | Path | list[str | Path]) -> None:
    """Encode chunks and store them in Chroma. Idempotent (rewrites the collection).

    Accepts one JSONL or a list (multi-book index in one collection).
    The manifest records every file, so retrieve.py always covers exactly
    what is indexed. ids stay per-file deterministic (same scheme as the
    BM25 side uses), so order of files must stay stable across rebuilds.
    """
    import chromadb

    jsonl_paths = _normalize_jsonl_paths(jsonl_paths)

    # PART 1: texts -> embedding matrix, file by file.
    # Multilingual encoder: UA query and EN chunk land in the same
    # neighborhood of the vector space, so no translation is needed.
    settings = get_settings()
    encode_docs, _ = load_encoder(settings.embedding_model)
    all_ids, all_texts, all_metas = [], [], []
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
        texts = [c["text"] for c in chunks]
        all_embs.append(np.asarray(encode_docs(texts)))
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
            all_ids.append(doc_id)
            all_texts.append(c["text"])
            # page_type defaults for JSONLs built before matter tagging.
            # lang defaults per-book (detected above); Chroma where-filters
            # need it flat for language-filtered retrieval.
            all_metas.append({"system": c["system"], "sourcebook": c["sourcebook"],
                              "page": c["page"],
                              "page_type": c.get("page_type", "Content"),
                              "lang": book_lang})
    embeddings = np.vstack(all_embs)
    # Encoder returns unit-length vectors, so cosine distance == dot product.
    # Must match the collection metric (hnsw:space=cosine in Part 2).
    log.info("Encoded %d chunks from %d book(s) -> matrix %s",
             len(all_texts), len(jsonl_paths), embeddings.shape)

    # PART 2: matrix + metadata -> Chroma on disk.
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    # Idempotency: drop the old collection so re-runs never duplicate rows.
    with contextlib.suppress(Exception):  # first run — nothing to drop
        client.delete_collection(COLLECTION_NAME)
    collection = client.get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine",
                  # Generous ANN params for our scale (5k vectors, ms queries):
                  # default search scope strands traversal in graph regions and
                  # misses 0.83-cosine neighbors entirely (measured 2026-10:
                  # true top-8 absent from top-50 on defaults).
                  "hnsw:construction_ef": 200, "hnsw:M": 32,
                  "hnsw:search_ef": 100})
    # Deterministic ids: re-running the same book yields the same addresses.
    # Metadatas must be flat key/value pairs (no nesting) — Chroma
    # uses them for where-filters in search().
    collection.add(
        ids=all_ids,
        embeddings=embeddings.tolist(),
        documents=all_texts,
        metadatas=all_metas,
    )
    log.info("Indexed %d chunks -> %s", collection.count(),
             settings.chroma_dir)
    # Manifest: the single source of truth for "what is in the index".
    # retrieve.py builds its BM25 side from these files, so both halves of
    # hybrid search can never disagree about the corpus again.
    import json

    settings.meta_path.parent.mkdir(parents=True, exist_ok=True)
    settings.meta_path.write_text(
        json.dumps({"books": [manifest_book_path(p, settings.data_dir)
                              for p in jsonl_paths],
                    "model": settings.embedding_model,
                    "count": collection.count(), "languages": lang_map},
                   ensure_ascii=False, indent=1),
        encoding="utf-8")

    # PART 3: MarianMT model pre-warm — the user runs zero manual commands.
    # Runs AFTER the collection + manifest writes, so a model download
    # failure can never affect the index; retrieval falls back to the raw
    # query. Models cache on first load (~70-80MB per direction).
    try:
        ensure_translation_packs(lang_map)
    except Exception as exc:
        log.warning("translation model pre-warm skipped: %s", exc)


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

    Returns {(src, tgt): usable}. MarianMT models download from HF Hub on
    first use and cache locally — no pack manager, no pivot, no manual setup.
    Each failure is only logged — the index build already succeeded, and
    retrieval falls back to the raw query. Injectable ensure_fn keeps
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

    # CLI only: .env -> process env (keys, RAGOUT_*). The library itself
    # never loads .env, so an importing server never inherits these keys.
    from dotenv import load_dotenv

    load_dotenv()

    # Paths from argv (multi-book); no default book (ADR-0002).
    if not sys.argv[1:]:
        raise SystemExit("usage: python -m ragout.index CHUNKS.jsonl "
                         "[MORE.jsonl ...]")
    build_index(sys.argv[1:])
