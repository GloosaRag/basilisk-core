"""Step 3 — Index: JSONL chunks -> embeddings -> ChromaDB.

Model: EMBEDDING_MODEL (multilingual: UA query finds EN text).
Encoder switch: load_encoder() -> (encode_docs, encode_queries);
both sides must share it. e5 models need the query prefix (E5_QUERY_PREFIX).
Storage: persistent Chroma in data/index/chroma/, cosine space,
idempotent rebuild (delete + recreate COLLECTION_NAME).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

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


def load_encoder(model_name: str = EMBEDDING_MODEL):
    """Return (encode_docs, encode_queries) -> normalized np matrices.

    Supports sentence-transformers and model2vec (minishlab/*) checkpoints.
    Single switch for index + query: both sides must share it, otherwise
    query and corpus live in different spaces and cosine is garbage.
    e5-family models need the query prefix on the query side only.
    """
    if "minishlab" in model_name or "model2vec" in model_name:
        from model2vec import StaticModel

        m = StaticModel.from_pretrained(model_name)

        def encode(texts):
            v = np.asarray(m.encode(texts), dtype=np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        return encode, encode
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_name)

    def encode_docs(texts):
        return m.encode(texts, batch_size=32, show_progress_bar=True,
                        normalize_embeddings=True)

    if "e5" in model_name.lower():
        return encode_docs, lambda texts: encode_docs(
            [E5_QUERY_PREFIX + t for t in texts])
    return encode_docs, encode_docs


def build_index(jsonl_path: str | Path = "data/processed/srd51.jsonl") -> None:
    """Encode chunks and store them in Chroma. Idempotent (rewrites the collection)."""
    import chromadb

    # PART 1 (done): texts -> embedding matrix.
    # Multilingual encoder: UA query and EN chunk land in the same
    # neighborhood of the vector space, so no translation is needed.
    chunks = load_chunks(jsonl_path)
    texts = [c["text"] for c in chunks]
    encode_docs, _ = load_encoder()
    embeddings = np.asarray(encode_docs(texts))
    # Encoder returns unit-length vectors, so cosine distance == dot product.
    # Must match the collection metric (hnsw:space=cosine in Part 2).
    print(f"Encoded {len(texts)} chunks -> matrix {embeddings.shape}")

    # PART 2: matrix + metadata -> Chroma on disk.
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # Idempotency: drop the old collection so re-runs never duplicate rows.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # first run — nothing to drop
    collection = client.get_or_create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    # Deterministic ids: re-running the same book yields the same addresses.
    ids = [f"{c['sourcebook']}-p{c['page']}-{i}" for i, c in enumerate(chunks)]
    # Metadatas must be flat key/value pairs (no nesting) — Chroma
    # uses them for where-filters in search().
    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[
            {"system": c["system"], "sourcebook": c["sourcebook"], "page": c["page"]}
            for c in chunks
        ],
    )
    print(f"Indexed {collection.count()} chunks -> {CHROMA_DIR}")
    # Manifest: the single source of truth for "what is in the index".
    # retrieve.py builds its BM25 side from these files, so both halves of
    # hybrid search can never disagree about the corpus again.
    import json

    Path(META_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(META_PATH).write_text(
        json.dumps({"books": [str(jsonl_path)], "model": EMBEDDING_MODEL,
                    "count": collection.count()},
                   ensure_ascii=False, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    build_index()
