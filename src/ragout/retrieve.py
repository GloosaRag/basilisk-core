"""Step 4 — Retrieve WITHOUT LLM: query -> top-k chunks.

search(): same encoder as the index -> PersistentClient ->
collection.query with where-filter -> [{"text","metadata","score","page"}].
hybrid_search(): vector top-50 + BM25 top-50 fused by RRF (--hybrid flag).
Run: python -m ragout.retrieve "how does grapple work?" --k 5 [--hybrid]

Status: 5/5 golden_qa queries in top-5 via hybrid (grapple/death/rest #0-1,
fireball #3, plate #2). If it regresses — tune chunk_size/k, not the LLM.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .index import CHROMA_DIR, COLLECTION_NAME, META_PATH

# Fallback corpus if the index has no manifest (built before manifests).
JSONL_PATH = "data/processed/srd51.jsonl"
# system filter -> (BM25Okapi, pool chunks, pool ids). Built once per process:
# tokenizing 2533 docs costs ~1s and must not repeat on every query.
# Stale if the JSONL changes mid-process (MVP caveat, restart to refresh).
_BM25_CACHE: dict = {}


def search(query: str, k: int = 5, system: str | None = "dnd-5e") -> list[dict]:
    """Find top-k chunks.

    Returns:
        List of {"text", "metadata", "score", "page"}
    """
    import chromadb

    # Same encoder as build_index() via the shared switch in .index:
    # query must land in the same vector space, otherwise cosine is garbage.
    from .index import load_encoder

    _, encode_queries = load_encoder()
    q_emb = encode_queries([query])
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # get_collection (not get_or_create): searching a missing index must fail
    # loudly and tell you to run Step 3, not silently create an empty one.
    collection = client.get_collection(COLLECTION_NAME)
    res = collection.query(
        query_embeddings=q_emb.tolist(),
        n_results=k,
        where={"system": system} if system else None,
    )
    # Chroma returns one list per query embedding — unwrap index [0].
    # Distances are cosine distances (0 = identical); score = 1 - distance
    # reads as similarity (1 = identical).
    hits = []
    for doc_id, text, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({
            "id": doc_id,  # join key for hybrid fusion (main() ignores it)
            "text": text,
            "metadata": meta,
            "score": 1.0 - dist,
            "page": meta.get("page"),
        })
    return hits


def _tokenize(text: str) -> list[str]:
    # Latin/number tokens only. The corpus is EN; a UA query contributes its
    # EN proper nouns (Fireball, plate) + numbers (1500) — exactly the terms
    # the vector half is blind to. UA words never match EN text; matching
    # them is the vector half's job, not BM25's.
    return re.findall(r"[a-z0-9]+", text.lower())


def _index_books() -> list[str]:
    # Which JSONLs the Chroma index was built from (manifest written by
    # build_index()). BM25 must cover exactly this corpus — a hardcoded path
    # desyncs the two hybrid halves the moment a second book is indexed
    # (observed: KeyError on handbook2024ru-* ids against an srd51 pool).
    import json

    try:
        books = json.loads(Path(META_PATH).read_text(encoding="utf-8"))["books"]
        if books:
            return [str(b) for b in books]
    except (OSError, ValueError, KeyError):
        pass  # no/invalid manifest -> legacy default below
    return [JSONL_PATH]


def _bm25_for_system(system: str | None):
    """Build (once, cached) the BM25 side-index over system-filtered chunks."""
    from rank_bm25 import BM25Okapi

    from .index import load_chunks

    if system not in _BM25_CACHE:
        pool, pool_ids = [], []
        for book in _index_books():
            for i, c in enumerate(load_chunks(book)):
                if system is None or c.get("system") == system:
                    pool.append(c)
                    # ids MUST equal build_index()'s (global enumerate over the
                    # JSONL file) — otherwise fusion joins the wrong docs. Silent
                    # corruption class: everything runs, ranks look sane, docs wrong.
                    pool_ids.append(f"{c['sourcebook']}-p{c['page']}-{i}")
        bm25 = BM25Okapi([_tokenize(c["text"]) for c in pool])
        _BM25_CACHE[system] = (bm25, pool, pool_ids)
    return _BM25_CACHE[system]


def hybrid_search(query: str, k: int = 5, system: str | None = "dnd-5e",
                  depth: int = 50) -> list[dict]:
    """Vector top-50 + BM25 top-50 fused by RRF. Same hit format as search().

    RRF (Reciprocal Rank Fusion): score(doc) = sum over rankings of
    1/(60 + rank). Rank-based (not score-based), so the incompatible scales
    of cosine similarity and BM25 never meet directly — no weight tuning.
    Docs outside both top-50s can't surface (fine at our scale).
    """
    RRF_K = 60  # standard dampening constant: rank 0 weighs ~4x rank 180
    vec_hits = search(query, k=depth, system=system)
    bm25, pool, pool_ids = _bm25_for_system(system)
    scores = bm25.get_scores(_tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:depth]
    rrf: dict[str, float] = {}
    for rank, h in enumerate(vec_hits):
        rrf[h["id"]] = rrf.get(h["id"], 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, i in enumerate(order):
        doc_id = pool_ids[i]
        rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    by_id = {doc_id: ch for doc_id, ch in zip(pool_ids, pool)}
    top = sorted(rrf, key=lambda d: rrf[d], reverse=True)[:k]
    return [{
        "id": d,
        "text": by_id[d]["text"],
        "metadata": {"system": by_id[d]["system"],
                     "sourcebook": by_id[d]["sourcebook"],
                     "page": by_id[d]["page"]},
        "score": rrf[d],
        "page": by_id[d]["page"],
    } for d in top]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ragout retrieval debug")
    parser.add_argument("query", help="Query (any language)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--system", default="dnd-5e",
                        help='"dnd-5e" or "all" to search everywhere')
    parser.add_argument("--hybrid", action="store_true",
                        help="fuse vector top-50 with BM25 via RRF")
    args = parser.parse_args()

    system = None if args.system == "all" else args.system
    hits = (hybrid_search(args.query, k=args.k, system=system)
            if args.hybrid else search(args.query, k=args.k, system=system))
    for i, h in enumerate(hits, 1):
        print(f"\n=== #{i} score={h.get('score'):.3f} page={h.get('page')} ===")
        print(h.get("text", "")[:800])


if __name__ == "__main__":
    main()
