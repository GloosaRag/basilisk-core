"""Step 3 — Index: JSONL chunks -> embeddings -> ChromaDB.

Model: EMBEDDING_MODEL (multilingual: UA query finds EN text).
Encoder switch: load_encoder() -> (encode_docs, encode_queries);
both sides must share it. e5 models need the query prefix (E5_QUERY_PREFIX).
Storage: persistent Chroma in data/index/chroma/, cosine space,
idempotent rebuild (delete + recreate COLLECTION_NAME).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
CHROMA_DIR = "data/index/chroma"
COLLECTION_NAME = "ragout"
# Manifest of what the index actually holds (written by build_index()).
META_PATH = "data/index/meta.json"

# LangMap: book language ID for translation fan-out (Task query-translation-fanout).
# Offline local detector (fast_langdetect); never a network call.
UNKNOWN_LANG = "unknown"
_LANG_SAMPLE_CHUNKS = 20
_LANG_SAMPLE_CHARS = 8000
# Query-side languages the fan-out in retrieve.py translates between
# (retrieve._content_words stopword sets + fanout query detection: uk/ru/en).
_FANOUT_QUERY_LANGS = ("uk", "ru", "en")

# Offline-first: models resolve from the local HF cache only. A missing
# model fails loudly instead of silently downloading (or hanging on
# rate limits). Override by exporting HF_HUB_OFFLINE=0.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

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


_ENCODERS: dict[str, tuple] = {}  # model_name -> (encode_docs, encode_queries)


def sample_book_text(chunks: list[dict],
                     max_chunks: int = _LANG_SAMPLE_CHUNKS,
                     max_chars: int = _LANG_SAMPLE_CHARS) -> str:
    """Join first N chunk texts (up to max_chars) for language ID. Pure."""
    parts = [c.get("text", "") for c in chunks[:max_chunks] if c.get("text")]
    return " ".join(parts)[:max_chars]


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


def detect_book_language(chunks: list[dict], detect_fn=None) -> str:
    """Book language from a chunk-text sample. Fail-safe -> 'unknown'.

    Default detector is the offline fast_langdetect import (lazy so the
    module stays import-light; local model, no network). When it fails or
    abstains (broken numpy/fasttext combo, empty sample), the Cyrillic
    script heuristic is the safety net. Pure core with an injectable
    boundary for tests.
    """
    sample = sample_book_text(chunks)
    lang = UNKNOWN_LANG
    if detect_fn is None:
        try:
            from fast_langdetect import detect_language as detect_fn
        except Exception:
            detect_fn = None
    if detect_fn is not None:
        lang = detect_text_language(sample, detect_fn)
    if lang == UNKNOWN_LANG:
        from .translate import guess_lang_by_script

        lang = guess_lang_by_script(sample) or UNKNOWN_LANG
    return lang


def load_encoder(model_name: str = EMBEDDING_MODEL):
    """Return (encode_docs, encode_queries) -> normalized np matrices.

    Supports sentence-transformers and model2vec (minishlab/*) checkpoints.
    Single switch for index + query: both sides must share it, otherwise
    query and corpus live in different spaces and cosine is garbage.
    e5-family models need the query prefix on the query side only.
    Cached per process: model weights load once (~20s), not per query.
    """
    if model_name in _ENCODERS:
        return _ENCODERS[model_name]
    if "minishlab" in model_name or "model2vec" in model_name:
        from model2vec import StaticModel

        m = StaticModel.from_pretrained(model_name)

        def encode(texts):
            v = np.asarray(m.encode(texts), dtype=np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        _ENCODERS[model_name] = (encode, encode)
        return _ENCODERS[model_name]
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_name)

    def encode_docs(texts):
        return m.encode(texts, batch_size=32, show_progress_bar=True,
                        normalize_embeddings=True)

    if "e5" in model_name.lower():
        _ENCODERS[model_name] = (encode_docs, lambda texts: encode_docs(
            [E5_QUERY_PREFIX + t for t in texts]))
    else:
        _ENCODERS[model_name] = (encode_docs, encode_docs)
    return _ENCODERS[model_name]


def build_index(jsonl_paths: str | Path | list[str | Path] = "data/processed/srd51.jsonl") -> None:
    """Encode chunks and store them in Chroma. Idempotent (rewrites the collection).

    Accepts one JSONL or a list (multi-book index in one collection).
    The manifest records every file, so retrieve.py always covers exactly
    what is indexed. ids stay per-file deterministic (same scheme as the
    BM25 side uses), so order of files must stay stable across rebuilds.
    """
    import chromadb

    # Single path still works (backward compatible) — normalize to a list.
    if isinstance(jsonl_paths, (str, Path)):
        jsonl_paths = [jsonl_paths]

    # PART 1: texts -> embedding matrix, file by file.
    # Multilingual encoder: UA query and EN chunk land in the same
    # neighborhood of the vector space, so no translation is needed.
    encode_docs, _ = load_encoder()
    all_ids, all_texts, all_metas = [], [], []
    all_embs = []
    lang_map: dict[str, str] = {}
    for jp in jsonl_paths:
        chunks = load_chunks(jp)
        # LangMap: one offline detection per book; exceptions -> 'unknown',
        # never breaks the build (fail-safe for translation fan-out).
        book_lang = detect_book_language(chunks)
        for sb in {c.get("sourcebook") for c in chunks if c.get("sourcebook")}:
            lang_map[sb] = book_lang
        texts = [c["text"] for c in chunks]
        all_embs.append(np.asarray(encode_docs(texts)))
        for i, c in enumerate(chunks):
            all_ids.append(f"{c['sourcebook']}-p{c['page']}-{i}")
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
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # Idempotency: drop the old collection so re-runs never duplicate rows.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # first run — nothing to drop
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
    log.info("Indexed %d chunks -> %s", collection.count(), CHROMA_DIR)
    # Manifest: the single source of truth for "what is in the index".
    # retrieve.py builds its BM25 side from these files, so both halves of
    # hybrid search can never disagree about the corpus again.
    import json

    Path(META_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(META_PATH).write_text(
        json.dumps({"books": [str(p) for p in jsonl_paths], "model": EMBEDDING_MODEL,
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
    return [(a, b) for q in _FANOUT_QUERY_LANGS
            for (a, b) in ((lang, q), (q, lang)) if a != b]


def ensure_translation_packs(lang_map: dict[str, str],
                              ensure_fn=None) -> dict[tuple[str, str], bool]:
    """Pre-warm MarianMT models for every fan-out pair. Never raises.

    Returns {(src, tgt): usable}. MarianMT models download from HF Hub on
    first use and cache locally — no pack manager, no pivot, no manual setup.
    Each failure is only logged — the index build already succeeded, and
    retrieval falls back to the raw query. Injectable ensure_fn keeps
    tests offline.
    """
    from .translate import translate as _translate

    def _default_ensure(src: str, tgt: str) -> bool:
        try:
            out = _translate("test", src, tgt)
            return bool(out)
        except Exception:
            return False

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

    # Paths from argv (multi-book), default = SRD alone.
    build_index(sys.argv[1:] or "data/processed/srd51.jsonl")
