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
    # TODO:
    #  1) chunks = load_chunks(jsonl_path)
    #  2) model = SentenceTransformer(EMBEDDING_MODEL)
    #  3) embeddings = model.encode([c["text"] for c in chunks], show_progress_bar=True)
    #  4) client = chromadb.PersistentClient(path=CHROMA_DIR)
    #  5) collection = client.get_or_create_collection(COLLECTION_NAME)
    #  6) collection.add(ids=[...], embeddings=[...], documents=[...], metadatas=[...])
    #  Hint: build ids as f"{sourcebook}-p{page}-{i}"
    raise NotImplementedError("Реалізуй мене на Кроці 3")


if __name__ == "__main__":
    build_index()
