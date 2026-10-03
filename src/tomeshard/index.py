"""Крок 3 — Index: JSONL чанки -> ембедінги -> ChromaDB.

ТВОЄ ЗАВДАННЯ: реалізувати build_index().
Модель: BAAI/bge-m3 (мультилінгвальна: UA-запит знаходить EN-текст).
Сховище: Chroma persistent в data/index/chroma/
"""

from __future__ import annotations

from pathlib import Path

EMBEDDING_MODEL = "BAAI/bge-m3"
CHROMA_DIR = "data/index/chroma"
COLLECTION_NAME = "tomeshard"


def load_chunks(jsonl_path: str | Path) -> list[dict]:
    """Прочитати JSONL з Кроку 2."""
    import json

    rows = []
    with Path(jsonl_path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_index(jsonl_path: str | Path = "data/processed/srd51.jsonl") -> None:
    """Закодувати чанки і покласти в Chroma. Ідемпотентно (перезаписує колекцію)."""
    # TODO:
    #  1) chunks = load_chunks(jsonl_path)
    #  2) model = SentenceTransformer(EMBEDDING_MODEL)
    #  3) embeddings = model.encode([c["text"] for c in chunks], show_progress_bar=True)
    #  4) client = chromadb.PersistentClient(path=CHROMA_DIR)
    #  5) collection = client.get_or_create_collection(COLLECTION_NAME)
    #  6) collection.add(ids=[...], embeddings=[...], documents=[...], metadatas=[...])
    #  Підказка: ids роби як f"{sourcebook}-p{page}-{i}"
    raise NotImplementedError("Реалізуй мене на Кроці 3")


if __name__ == "__main__":
    build_index()
