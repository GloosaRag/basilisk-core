"""Unit tests for retrieve.search paging + BM25 cache key — all mocked."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragout import retrieve

DOCS = [
    ("d0", [1.0, 0.0], "alpha text"),
    ("d1", [0.0, 1.0], "beta text"),
    ("d2", [0.7, 0.7], "gamma text"),
]


def make_collection(docs):
    col = MagicMock()

    def _get(where=None, limit=None, offset=0, include=None):
        page = docs[offset:offset + limit]
        return {"ids": [d[0] for d in page],
                "embeddings": [d[1] for d in page],
                "metadatas": [{"page": i, "system": "dnd-5e",
                               "sourcebook": "t"} for i, _ in enumerate(page)],
                "documents": [d[2] for d in page]}

    col.get.side_effect = _get
    return col


def run_search(col, **kwargs):
    with patch("chromadb.PersistentClient") as PC, \
         patch("ragout.index.load_encoder") as LE:
        PC.return_value.get_collection.return_value = col
        LE.return_value = (None, lambda texts: np.array(
            [[1.0, 0.0]], dtype=np.float32))
        return retrieve.search("q", **kwargs)


class SearchPaginationTest(unittest.TestCase):
    def test_ranks_across_pages(self):
        with patch.object(retrieve, "_SEARCH_PAGE_SIZE", 2):
            hits = run_search(make_collection(DOCS), k=2)
        # sims vs [1,0]: d0=1.0, d2=0.7, d1=0.0
        self.assertEqual([h["id"] for h in hits], ["d0", "d2"])
        self.assertAlmostEqual(hits[0]["score"], 1.0)

    def test_empty_index_returns_empty(self):
        self.assertEqual(run_search(make_collection([]), k=5), [])


class ManifestMtimeTest(unittest.TestCase):
    def test_none_when_manifest_missing(self):
        with patch.object(retrieve, "META_PATH", "/nonexistent/meta.json"):
            self.assertIsNone(retrieve._manifest_mtime())

    def test_cache_rebuilds_after_manifest_change(self):
        retrieve._BM25_CACHE.clear()
        self.addCleanup(retrieve._BM25_CACHE.clear)
        chunks = [{"text": "alpha beta", "system": "dnd-5e",
                   "sourcebook": "t", "page": 0}]
        with patch.object(retrieve, "_index_books", return_value=["b.jsonl"]), \
             patch("ragout.index.load_chunks", return_value=chunks), \
             patch("rank_bm25.BM25Okapi") as BM25, \
             patch.object(retrieve, "_manifest_mtime", side_effect=[1, 1, 2]):
            retrieve._bm25_for_system("dnd-5e")
            retrieve._bm25_for_system("dnd-5e")
            self.assertEqual(BM25.call_count, 1)
            retrieve._bm25_for_system("dnd-5e")
            self.assertEqual(BM25.call_count, 2)


if __name__ == "__main__":
    unittest.main()
