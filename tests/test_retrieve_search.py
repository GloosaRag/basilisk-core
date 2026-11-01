"""Unit tests for retrieve.search over the snapshot store + BM25 cache key."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import retrieve, settings
from basilisk.settings import Settings
from basilisk.store import ExactStore, Row

DOCS = [
    ("d0", [1.0, 0.0], "alpha text"),
    ("d1", [0.0, 1.0], "beta text"),
    ("d2", [0.7, 0.7], "gamma text"),
]


def make_store(docs, build="b1"):
    """ExactStore over (id, unit vector, text) rows (TZ C5.3)."""
    rows = [Row(d[0], d[2], {"page": i, "system": "dnd-5e", "sourcebook": "t"})
            for i, d in enumerate(docs)]
    vectors = np.array([d[1] for d in docs], dtype=np.float32).reshape(len(docs), 2)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return ExactStore(build, vectors / norms, rows)


def run_search(store, **kwargs):
    with patch.object(retrieve, "open_index", return_value=store), \
         patch("basilisk.index.load_encoder") as LE:
        LE.return_value = (None, lambda texts: np.array(
            [[1.0, 0.0]], dtype=np.float32))
        return retrieve.search("q", **kwargs)


class ExactSearchTest(unittest.TestCase):
    # Replaces the Chroma page-by-page test: the snapshot store ranks all
    # filtered rows exactly (C5.3), no paging left to test.
    def test_ranks_exactly(self):
        hits = run_search(make_store(DOCS), k=2)
        # sims vs [1,0]: d0=1.0, d2=0.707, d1=0.0
        self.assertEqual([h["id"] for h in hits], ["d0", "d2"])
        self.assertAlmostEqual(hits[0]["score"], 1.0)

    def test_empty_filter_returns_empty(self):
        self.assertEqual(run_search(make_store(DOCS), k=5, sourcebooks=[]), [])


class ManifestMtimeTest(unittest.TestCase):
    def test_none_when_manifest_missing(self):
        missing = Settings(data_dir=Path("/nonexistent/basilisk-data"))
        with settings.override(missing):
            self.assertIsNone(retrieve._manifest_mtime())

    def test_bm25_cache_rebuilds_after_a_new_build(self):
        # Was keyed on the manifest mtime; now on the build id (C5.4).
        retrieve._BM25_CACHE.clear()
        self.addCleanup(retrieve._BM25_CACHE.clear)
        builds = [make_store(DOCS, "b1"), make_store(DOCS, "b1"),
                  make_store(DOCS, "b2")]
        with patch.object(retrieve, "open_index", side_effect=builds), \
             patch("rank_bm25.BM25Okapi") as BM25:
            retrieve._bm25_for_system("dnd-5e")
            retrieve._bm25_for_system("dnd-5e")
            self.assertEqual(BM25.call_count, 1)
            retrieve._bm25_for_system("dnd-5e")
            self.assertEqual(BM25.call_count, 2)


class HybridRRFTest(unittest.TestCase):
    def test_fused_order_and_scores(self):
        vec_hits = [
            {"id": "x", "text": "vec x", "metadata": {}, "score": 0.9,
             "page": 0},
            {"id": "y", "text": "vec y", "metadata": {}, "score": 0.8,
             "page": 1},
        ]
        # Production invariant: vec ids come from the same index as the
        # BM25 pool, so every vec id exists in pool_ids. A vec-only id
        # outside the pool would KeyError in the join below.
        pool = [
            {"text": "bm25 x", "system": "dnd-5e", "sourcebook": "s",
             "page": 0},
            {"text": "bm25 y", "system": "dnd-5e", "sourcebook": "s",
             "page": 1},
            {"text": "bm25 z", "system": "dnd-5e", "sourcebook": "s",
             "page": 2},
        ]
        pool_ids = ["x", "y", "z"]
        bm25 = MagicMock()
        # y rank 0, z rank 1, x rank 2 on the BM25 side.
        bm25.get_scores.return_value = [0.5, 3.0, 1.0]
        with patch.object(retrieve, "search", return_value=vec_hits), \
             patch.object(retrieve, "_bm25_for_system",
                          return_value=(bm25, pool, pool_ids)), \
             patch.object(retrieve, "_content_words", return_value="query"):
            hits = retrieve.hybrid_search("query", k=3, depth=3,
                                              store=MagicMock())
        # RRF(60): vec x=1/61, y=1/62; bm25 y+=1/61, z=1/62, x+=1/63.
        # y (both sides) > x (both sides) > z (bm25-only).
        self.assertEqual([h["id"] for h in hits], ["y", "x", "z"])
        self.assertAlmostEqual(hits[0]["score"], 1.0 / 62 + 1.0 / 61)
        self.assertAlmostEqual(hits[1]["score"], 1.0 / 61 + 1.0 / 63)
        self.assertAlmostEqual(hits[2]["score"], 1.0 / 62)
        self.assertEqual(hits[2]["text"], "bm25 z")

    def test_bm25_none_degrades_to_vector(self):
        vec_hits = [
            {"id": f"v{i}", "text": f"t{i}", "metadata": {}, "score": 0.9,
             "page": i} for i in range(3)
        ]
        with patch.object(retrieve, "search", return_value=vec_hits), \
             patch.object(retrieve, "_bm25_for_system",
                          return_value=(None, [], [])):
            hits = retrieve.hybrid_search("query", k=2, depth=3,
                                              store=MagicMock())
        self.assertEqual(hits, vec_hits[:2])

    def test_zero_score_docs_get_no_bm25_vote(self):
        # TZ C6.1: with some BM25 signal, docs that match no query term
        # (score 0) must not fill the BM25 ranking and earn RRF votes.
        vec_hits = [{"id": "x", "text": "vec x", "metadata": {},
                     "score": 0.9, "page": 0}]
        pool = [{"text": t, "system": "dnd-5e", "sourcebook": "s", "page": i}
                for i, t in enumerate(["bm25 x", "bm25 y", "bm25 z"])]
        bm25 = MagicMock()
        bm25.get_scores.return_value = [0.0, 2.0, 0.0]
        with patch.object(retrieve, "search", return_value=vec_hits), \
             patch.object(retrieve, "_bm25_for_system",
                          return_value=(bm25, pool, ["x", "y", "z"])), \
             patch.object(retrieve, "_content_words", return_value="query"):
            hits = retrieve.hybrid_search("query", k=3, depth=3,
                                              store=MagicMock())
        self.assertEqual(sorted(h["id"] for h in hits), ["x", "y"])
        x = next(h for h in hits if h["id"] == "x")
        self.assertAlmostEqual(x["score"], 1.0 / 61)  # vector vote only


class PerBookSearchTest(unittest.TestCase):
    def test_round_robin_interleaves_and_caps(self):
        def fake_hybrid(query, k=5, system="dnd-5e", sourcebooks=None,
                        content_only=False):
            book = sourcebooks[0]
            return [{"id": f"{book}-{i}", "text": f"t {book} {i}",
                     "metadata": {"sourcebook": book, "page": i},
                     "score": 0.9 - 0.1 * i, "page": i}
                    for i in range(k)]

        with patch.object(retrieve, "_sourcebooks",
                          return_value=["b1", "b2"]), \
             patch.object(retrieve, "hybrid_search",
                          side_effect=fake_hybrid):
            hits = retrieve.per_book_search("q", k=3)
        self.assertEqual([h["id"] for h in hits],
                         ["b1-0", "b2-0", "b1-1"])

    def test_unknown_books_returns_empty_without_search(self):
        with patch.object(retrieve, "_sourcebooks",
                          return_value=["b1", "b2"]), \
             patch.object(retrieve, "hybrid_search") as hyb:
            hits = retrieve.per_book_search("q", k=3,
                                            sourcebooks=["nope"])
        self.assertEqual(hits, [])
        hyb.assert_not_called()


class BoundaryValidationTest(unittest.TestCase):
    def test_search_k_zero_raises_value_error(self):
        with self.assertRaises(ValueError):
            retrieve.search("q", k=0)

    def test_hybrid_depth_zero_raises_value_error(self):
        with self.assertRaises(ValueError):
            retrieve.hybrid_search("q", k=5, depth=0)


if __name__ == "__main__":
    unittest.main()
