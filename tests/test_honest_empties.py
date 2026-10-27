"""Honest empties and a missing index (TZ C6.2, audit CORE-34/35).

sources == [] (and unknown sources) must come back empty in every
retrieval mode — never "all books"; no index must be a clear "build the
index" error, not a FileNotFoundError on some book. Real store in a temp
data dir; fake encoder; no models.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from basilisk import index, pipeline, retrieve, settings, store
from basilisk.api import ExecutionContext, IndexNotReadyError, RagEngine, SearchRequest
from basilisk.settings import Settings
from basilisk.store import IndexFormatError

LIBRARY = ExecutionContext.local()


def enc(texts):
    rng = np.random.default_rng(0)
    v = rng.standard_normal((len(texts), 8)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class HonestEmptiesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.s = Settings(data_dir=Path(cls.tmp.name) / "data")
        cls.s.processed_dir.mkdir(parents=True)
        paths = []
        for book in ("srd51", "phb"):
            path = cls.s.processed_dir / f"{book}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for i in range(4):
                    f.write(json.dumps({"text": f"{book} grapple rule {i}", "system": "dnd-5e",
                                        "sourcebook": book, "page": i}) + "\n")
            paths.append(path)
        cls.patches = [
            mock.patch.object(index, "load_encoder", lambda name=None: (enc, enc)),
            mock.patch.object(index, "detect_book_language", lambda c, fn=None: "en"),
            mock.patch.object(index, "ensure_translation_packs", lambda m, ensure_fn=None: {}),
            settings.override(cls.s),
        ]
        for p in cls.patches:
            p.__enter__()
        store.clear_cache()
        index.build_index(paths)

    @classmethod
    def tearDownClass(cls):
        for p in reversed(cls.patches):
            p.__exit__(None, None, None)
        store.clear_cache()
        retrieve._BM25_CACHE.clear()
        cls.tmp.cleanup()

    def test_every_mode_returns_nothing_for_no_or_unknown_books(self):
        modes = {
            "search": lambda b: retrieve.search("grapple", k=3, sourcebooks=b),
            "hybrid": lambda b: retrieve.hybrid_search("grapple", k=3, sourcebooks=b),
            "per_book": lambda b: retrieve.per_book_search("grapple", k=3, sourcebooks=b),
            "fanout": lambda b: retrieve.fanout_search(
                "grapple", k=3, sourcebooks=b, lang_map={"srd51": "en", "phb": "en"},
                detect_fn=lambda q: None),
            "pipeline": lambda b: pipeline.retrieve(
                "grapple", pipeline.QueryOptions(sourcebooks=b, use_intent=False,
                                                 query_lang_detect_fn=lambda q: None)).hits,
        }
        for name, run in modes.items():
            for books in ([], ["nope"]):
                with self.subTest(mode=name, books=books):
                    self.assertEqual(run(books), [])
            with self.subTest(mode=name, books=None):
                self.assertTrue(run(None))  # sanity: the same call finds hits

    def test_one_book_scope_never_leaks_the_other(self):
        hits = retrieve.hybrid_search("grapple", k=8, sourcebooks=["phb"])
        self.assertTrue(hits)
        self.assertEqual({h["metadata"]["sourcebook"] for h in hits}, {"phb"})


class MissingIndexTest(unittest.TestCase):
    def test_no_index_is_a_clear_error_in_the_core_and_the_facade(self):
        with tempfile.TemporaryDirectory() as tmp, \
                settings.override(Settings(data_dir=Path(tmp))):
            store.clear_cache()
            with self.assertRaisesRegex(IndexFormatError, "build the index first"):
                retrieve.search("grapple", k=1)
            with self.assertRaises(IndexNotReadyError):
                RagEngine(ports=None).search(SearchRequest(query="grapple", use_intent=False),
                                             context=LIBRARY)


if __name__ == "__main__":
    unittest.main()
