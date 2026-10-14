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
    for jp in jsonl_paths:
        chunks = load_chunks(jp)
        texts = [c["text"] for c in chunks]
        all_embs.append(np.asarray(encode_docs(texts)))
        for i, c in enumerate(chunks):
            all_ids.append(f"{c['sourcebook']}-p{c['page']}-{i}")
            all_texts.append(c["text"])
            # page_type defaults for JSONLs built before matter tagging.
            all_metas.append({"system": c["system"], "sourcebook": c["sourcebook"],
                              "page": c["page"],
                              "page_type": c.get("page_type", "Content")})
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
                    "count": collection.count()},
                   ensure_ascii=False, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    import sys

    # Paths from argv (multi-book), default = SRD alone.
    build_index(sys.argv[1:] or "data/processed/srd51.jsonl")
