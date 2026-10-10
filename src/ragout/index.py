"""Step 3 — Index: JSONL chunks -> embeddings -> ChromaDB.

YOUR TASK: implement build_index().
Model: BAAI/bge-m3 (multilingual: UA query finds EN text).
Storage: persistent Chroma in data/index/chroma/
"""

from __future__ import annotations

from pathlib import Path

EMBEDDING_MODEL = "BAAI/bge-m3"
CHROMA_DIR = "data/index/chroma"
COLLECTION_NAME = "ragout"


def load_chunks(jsonl_path: str | Path) -> list[dict]:
    """Read JSONL produced in Step 2."""
    import json

    rows = []
    with Path(jsonl_path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_index(jsonl_path: str | Path = "data/processed/srd51.jsonl") -> None:
    """Encode chunks and store them in Chroma. Idempotent (rewrites the collection)."""
    import chromadb
    from sentence_transformers import SentenceTransformer

    # PART 1 (done): texts -> embedding matrix.
    # bge-m3 is multilingual: UA query and EN chunk land in the same
    # neighborhood of the vector space, so no translation is needed.
    chunks = load_chunks(jsonl_path)
    texts = [c["text"] for c in chunks]
    model = SentenceTransformer(EMBEDDING_MODEL)
    # normalize=True: unit-length vectors, so cosine distance == dot product.
    # Must match the collection metric (hnsw:space=cosine in Part 2).
    embeddings = model.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )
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


if __name__ == "__main__":
    build_index()
