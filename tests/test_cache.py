"""Thread-safe loader caches and warmup (TZ C3.3, audit CORE-24/54/77).

The server calls the core from a worker-thread pool: two cold requests
must load a model once, a failed load must not stick, and the book-filter
cache must keep None (all books) and [] (no book) apart. Everything is
faked — no models, no index, no network.
"""

import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from basilisk import index, retrieve, settings, translate
from basilisk._cache import KeyedCache
from basilisk.api import RagEngine, WarmupReport
from basilisk.settings import Settings
from basilisk.store import ExactStore, Row


def hammer(n, fn):
    """Run fn in n threads released together; return their results."""
    barrier = threading.Barrier(n)
    results, errors = [None] * n, []

    def worker(i):
        barrier.wait()
        try:
            results[i] = fn()
        except Exception as e:  # pragma: no cover - surfaced below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


class KeyedCacheTest(unittest.TestCase):
    def test_concurrent_cold_callers_build_once(self):
        cache, calls = KeyedCache(), []

        def slow():
            calls.append(1)
            time.sleep(0.05)
            return object()

        results = hammer(8, lambda: cache.get_or_create("k", slow))
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(r is results[0] for r in results))

    def test_other_keys_do_not_wait_for_a_slow_key(self):
        cache, gate = KeyedCache(), threading.Event()
        slow = threading.Thread(
            target=lambda: cache.get_or_create("slow", lambda: gate.wait(2)))
        slow.start()
        started = time.perf_counter()
        self.assertEqual(cache.get_or_create("fast", lambda: 1), 1)
        self.assertLess(time.perf_counter() - started, 0.5)
        gate.set()
        slow.join()

    def test_a_failed_build_is_not_cached(self):
        cache, attempts = KeyedCache(), []

        def flaky():
            attempts.append(1)
            if len(attempts) == 1:
                raise OSError("download failed")
            return "model"

        with self.assertRaises(OSError):
            cache.get_or_create("k", flaky)
        self.assertNotIn("k", cache)
        self.assertEqual(cache.get_or_create("k", flaky), "model")

    def test_lru_bound_evicts_least_recently_used(self):
        cache = KeyedCache(maxsize=2)
        cache.get_or_create("a", lambda: 1)
        cache.get_or_create("b", lambda: 2)
        cache.get_or_create("a", lambda: 99)  # touch a
        cache.get_or_create("c", lambda: 3)
        self.assertIn("a", cache)
        self.assertNotIn("b", cache)
        self.assertEqual(len(cache), 2)

    def test_maxsize_validated(self):
        with self.assertRaises(ValueError):
            KeyedCache(maxsize=0)


class EncoderCacheTest(unittest.TestCase):
    def setUp(self):
        index._ENCODERS.clear()
        self.addCleanup(index._ENCODERS.clear)

    def test_concurrent_cold_start_loads_the_model_once(self):
        built = []

        def fake_build(name):
            built.append(name)
            time.sleep(0.05)
            return ("docs", "queries")

        with mock.patch.object(index, "_build_encoder", fake_build):
            results = hammer(6, lambda: index.load_encoder("e5-test"))
        self.assertEqual(built, ["e5-test"])
        self.assertTrue(all(r == ("docs", "queries") for r in results))

    def test_query_side_has_no_progress_bar(self):
        seen = []

        class FakeST:
            def __init__(self, name, local_files_only):
                pass

            def encode(self, texts, **kw):
                seen.append(kw["show_progress_bar"])
                return texts

        fake = types.ModuleType("sentence_transformers")
        fake.SentenceTransformer = FakeST
        with mock.patch.dict(sys.modules, {"sentence_transformers": fake}):
            docs, queries = index.load_encoder("intfloat/multilingual-e5-small")
            self.assertEqual(queries(["q"]), ["query: q"])
            docs(["d"])
        self.assertEqual(seen, [False, True])


class MarianCacheTest(unittest.TestCase):
    def setUp(self):
        translate._marianmt_cache.clear()
        self.addCleanup(translate._marianmt_cache.clear)
        # Hermetic: offline loads resolve the cached snapshot first; CI has
        # no HF cache, so the fake transformers must not depend on one.
        snap = mock.patch.object(translate, "_local_snapshot",
                                 side_effect=lambda model_id: model_id)
        snap.start()
        self.addCleanup(snap.stop)

    def fake_transformers(self, loads, fail_first=False):
        def from_pretrained(model_id, local_files_only):
            loads.append(model_id)
            if fail_first and len(loads) == 1:
                raise OSError("offline")
            time.sleep(0.02)
            return object()

        cls = type("Fake", (), {"from_pretrained": staticmethod(from_pretrained)})
        mod = types.ModuleType("transformers")
        mod.MarianMTModel = mod.MarianTokenizer = cls
        return mock.patch.dict(sys.modules, {"transformers": mod})

    def test_concurrent_loads_of_one_pair_happen_once(self):
        loads = []
        with self.fake_transformers(loads):
            results = hammer(5, lambda: translate._load_marianmt("uk", "en"))
        self.assertEqual(len(loads), 2)  # tokenizer + model, one flight
        self.assertTrue(all(r is results[0] for r in results))

    def test_failed_load_falls_back_and_retries_later(self):
        loads = []
        with self.fake_transformers(loads, fail_first=True):
            self.assertIsNone(translate._load_marianmt("uk", "en"))
            self.assertIsNotNone(translate._load_marianmt("uk", "en"))

    def test_unsupported_pair_is_cached_as_none(self):
        self.assertIsNone(translate._load_marianmt("uk", "xx"))
        self.assertIn(("uk", "xx"), translate._marianmt_cache)


class Bm25CacheKeyTest(unittest.TestCase):
    def setUp(self):
        retrieve._BM25_CACHE.clear()
        self.addCleanup(retrieve._BM25_CACHE.clear)
        rows = [Row("srd51-p70-0", "grapple athletics",
                    {"system": "dnd-5e", "sourcebook": "srd51", "page": 70,
                     "page_type": "Content"})]
        store = ExactStore("b1", np.ones((1, 2), dtype=np.float32) / 2 ** 0.5, rows)
        patcher = mock.patch.object(retrieve, "open_index", return_value=store)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_empty_book_filter_never_gets_the_all_books_pool(self):
        _, all_pool, _ = retrieve._bm25_for_system("dnd-5e", None)
        bm25, empty_pool, _ = retrieve._bm25_for_system("dnd-5e", [])
        self.assertEqual(len(all_pool), 1)
        self.assertEqual(empty_pool, [])
        self.assertIsNone(bm25)

    def test_book_order_does_not_split_the_cache(self):
        a = retrieve._bm25_for_system("dnd-5e", ["srd51", "phb"])
        b = retrieve._bm25_for_system("dnd-5e", ["phb", "srd51"])
        self.assertIs(a, b)


class WarmupTest(unittest.TestCase):
    def test_reports_failures_instead_of_raising(self):
        missing = Settings(data_dir=Path("/nonexistent/basilisk-data"))
        with settings.override(missing), \
                mock.patch.object(index, "load_encoder",
                                  side_effect=OSError("no weights")):
            report = RagEngine().warmup()
        self.assertIsInstance(report, WarmupReport)
        self.assertFalse(report.index_ready)
        self.assertFalse(report.encoder)
        self.assertFalse(report.bm25)
        self.assertEqual(report.translation, {})

    def test_loads_every_stage_when_the_index_is_ready(self):
        engine = RagEngine()
        ready = mock.Mock(index_ready=True)
        with mock.patch.object(RagEngine, "status", return_value=ready), \
                mock.patch.object(index, "load_encoder") as enc, \
                mock.patch.object(retrieve, "_bm25_for_system") as bm25, \
                mock.patch.object(retrieve, "load_lang_map",
                                  return_value={"srd51": "en"}), \
                mock.patch.object(index, "ensure_translation_packs",
                                  return_value={("uk", "en"): True,
                                                ("ru", "en"): False}):
            report = engine.warmup()
        enc.assert_called_once()
        bm25.assert_called_once()
        self.assertTrue(report.encoder and report.bm25)
        self.assertEqual(report.translation, {"uk->en": True, "ru->en": False})


if __name__ == "__main__":
    unittest.main()
