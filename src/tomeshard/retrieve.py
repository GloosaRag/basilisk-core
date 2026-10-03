"""Крок 4 — Retrieve БЕЗ LLM: запит -> top-k чанків.

ТВОЄ ЗАВДАННЯ: реалізувати search().
Запуск: python -m tomeshard.retrieve "як працює grapple?" --k 5

Done-критерій: на 5 ручних запитах (grapple, fireball, death saves,
long rest) в топ-5 є правильна сторінка. Якщо нема — крути
chunk_size/k, а не LLM.
"""

from __future__ import annotations

import argparse

from .index import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL


def search(query: str, k: int = 5, system: str | None = "dnd-5e") -> list[dict]:
    """Знайти top-k чанків.

    Returns:
        Список {"text", "metadata", "score", "page"}
    """
    # TODO:
    #  1) model = SentenceTransformer(EMBEDDING_MODEL)
    #  2) q_emb = model.encode([query])
    #  3) client = chromadb.PersistentClient(path=CHROMA_DIR)
    #  4) collection.query(query_embeddings=q_emb, n_results=k,
    #         where={"system": system} if system else None)
    raise NotImplementedError("Реалізуй мене на Кроці 4")


def main() -> None:
    parser = argparse.ArgumentParser(description="TomeShard retrieval debug")
    parser.add_argument("query", help="Запит (можна українською)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--system", default="dnd-5e",
                        help='"dnd-5e" або "all" для пошуку всюди')
    args = parser.parse_args()

    system = None if args.system == "all" else args.system
    hits = search(args.query, k=args.k, system=system)
    for i, h in enumerate(hits, 1):
        print(f"\n=== #{i} score={h.get('score'):.3f} page={h.get('page')} ===")
        print(h.get("text", "")[:800])


if __name__ == "__main__":
    main()
