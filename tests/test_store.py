"""Index snapshots, exact serving, atomic builds (TZ C5.2-C5.4).

Real files in a temp data dir; the encoder is a deterministic fake and
Chroma (for the migration) a stand-in module — no models, no network.
"""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from basilisk import index, retrieve, settings, store
from basilisk.settings import Settings
from basilisk.store import ExactStore, IndexFormatError, Row

DIM = 8


def fake_encode(texts):
    """Deterministic unit vectors from the text (hash -> seed)."""
    out = []
    for t in texts:
        rng = np.random.default_rng(abs(hash(t)) % (2**32))
        v = rng.standard_normal(DIM).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def write_book(path: Path, book: str, n: int, page_type="Content"):
    with path.open("w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"text": f"{book} rule {i} grapple", "system": "dnd-5e",
                                "sourcebook": book, "page": i + 1,
                                "page_type": page_type if i == 0 else "Content"}) + "\n")
    return path


class DataDirCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Settings(data_dir=Path(tmp.name) / "data")
        self.s.processed_dir.mkdir(parents=True)
        for target, obj, value in (
                ("load_encoder", index, lambda name=None: (fake_encode, fake_encode)),
                ("detect_book_language", index, lambda chunks, fn=None: "en"),
                ("ensure_translation_packs", index, lambda m, ensure_fn=None: {})):
            p = mock.patch.object(obj, target, value)
            p.start()
            self.addCleanup(p.stop)
        ctx = settings.override(self.s)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        store.clear_cache()
        self.addCleanup(store.clear_cache)
        retrieve._BM25_CACHE.clear()
        self.addCleanup(retrieve._BM25_CACHE.clear)

    def book(self, name, n=4, page_type="Content"):
        return write_book(self.s.processed_dir / f"{name}.jsonl", name, n, page_type)

    def manifest(self):
        return json.loads(self.s.meta_path.read_text(encoding="utf-8"))


class ExactStoreTest(unittest.TestCase):
    def make(self):
        rows = [Row(f"r{i}", f"t{i}", {"system": s, "sourcebook": b, "page": i,
                                       "page_type": pt})
                for i, (s, b, pt) in enumerate([("a", "x", "Content"), ("a", "y", "TOC"),
                                                ("b", "x", "Content")])]
        vectors = np.eye(3, dtype=np.float32)
        return ExactStore("b1", vectors, rows)

    def test_filters_are_masks_and_empty_books_match_nothing(self):
        st = self.make()
        q = np.array([1, 1, 1], dtype=np.float32) / 3 ** 0.5
        ids = lambda **kw: [h["id"] for h in st.search(q, k=5, notebook=None, **kw)]
        self.assertEqual(ids(system="a", sourcebooks=None, content_only=False), ["r0", "r1"])
        self.assertEqual(ids(system=None, sourcebooks=["x"], content_only=False), ["r0", "r2"])
        self.assertEqual(ids(system="a", sourcebooks=None, content_only=True), ["r0"])
        self.assertEqual(ids(system=None, sourcebooks=[], content_only=False), [])

    def test_exact_cosine_order_and_lexical_pool_share_rows(self):
        st = self.make()
        hits = st.search(np.array([0, 0.6, 0.8], dtype=np.float32), notebook=None, system=None,
                         sourcebooks=None, content_only=False, k=2)
        self.assertEqual([h["id"] for h in hits], ["r2", "r1"])
        pool, ids = st.lexical_pool(notebook=None, system="a", sourcebooks=None, content_only=False)
        self.assertEqual(ids, ["r0", "r1"])
        self.assertEqual(pool[0]["sourcebook"], "x")

    def test_wrong_query_dim_is_an_error(self):
        with self.assertRaises(IndexFormatError):
            self.make().search(np.ones(4, dtype=np.float32), notebook=None, system=None,
                               sourcebooks=None, content_only=False, k=1)


class BuildAndServeTest(DataDirCase):
    def test_build_writes_format_2_and_serves_exactly(self):
        build = index.build_index([self.book("srd51"), self.book("phb", 3)])
        m = self.manifest()
        self.assertEqual((m["format"], m["build"], m["count"], m["dim"]),
                         (2, build, 7, DIM))
        self.assertEqual(m["books"], ["processed/srd51.jsonl", "processed/phb.jsonl"])
        self.assertEqual(m["languages"], {"srd51": "en", "phb": "en"})
        hits = retrieve.search("srd51 rule 2 grapple", k=1)
        self.assertEqual(hits[0]["id"], "srd51-p3-2")
        self.assertEqual(retrieve._sourcebooks(), ["srd51", "phb"])

    def test_queries_never_read_chunk_files(self):
        index.build_index([self.book("srd51")])
        with mock.patch.object(index, "load_chunks",
                               side_effect=AssertionError("JSONL read on a query")):
            retrieve.hybrid_search("grapple", k=2)
            retrieve._sourcebooks()

    def test_a_failed_rebuild_leaves_the_previous_index_serving(self):
        first = index.build_index([self.book("srd51")])

        def broken(texts):
            raise RuntimeError("encoder crashed mid-build")

        with mock.patch.object(index, "load_encoder", lambda name=None: (broken, broken)), \
                self.assertRaises(RuntimeError):
            index.build_index([self.book("srd51", 6)])
        self.assertEqual(self.manifest()["build"], first)
        self.assertEqual(len(retrieve.search("grapple", k=10)), 4)

    def test_rebuild_switches_and_keeps_one_previous_build(self):
        a = index.build_index([self.book("srd51")])
        b = index.build_index([self.book("srd51", 5)])
        c = index.build_index([self.book("srd51", 6)])
        kept = sorted(p.name for p in (self.s.index_dir / "builds").iterdir())
        self.assertEqual(kept, sorted([b, c]))
        self.assertNotIn(a, kept)
        self.assertEqual(len(retrieve.search("grapple", k=10)), 6)

    def test_an_index_from_another_model_is_refused(self):
        index.build_index([self.book("srd51")])
        other = Settings(data_dir=self.s.data_dir, embedding_model="other/model")
        with settings.override(other), self.assertRaisesRegex(IndexFormatError, "other/model"):
            retrieve.search("grapple", k=1)

    def test_a_format_1_index_points_to_the_migration(self):
        self.s.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.s.meta_path.write_text(json.dumps({"books": [], "count": 3}))
        with self.assertRaisesRegex(IndexFormatError, "--migrate"):
            retrieve.search("grapple", k=1)


class MigrationTest(DataDirCase):
    def test_chroma_index_converts_with_the_same_ids_order_and_vectors(self):
        book = self.book("srd51", 3)
        chunks = index.load_chunks(book)
        ids = [index._chunk_doc_id(c, i) for i, c in enumerate(chunks)]
        vectors = fake_encode([c["text"] for c in chunks])
        stored = list(zip(ids, vectors.tolist(), [c["text"] for c in chunks], strict=True))[::-1]

        class Collection:
            def get(self, limit, offset, include):
                page = stored[offset:offset + limit]
                return {"ids": [r[0] for r in page], "embeddings": [r[1] for r in page],
                        "documents": [r[2] for r in page],
                        "metadatas": [{"system": "dnd-5e", "sourcebook": "srd51",
                                       "page": 1, "page_type": "Content", "lang": "en"}
                                      for _ in page]}

        fake = types.ModuleType("chromadb")
        fake.PersistentClient = lambda path: types.SimpleNamespace(
            get_collection=lambda name: Collection())
        self.s.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.s.meta_path.write_text(json.dumps({
            "books": ["processed/srd51.jsonl"], "model": self.s.embedding_model,
            "count": 3, "languages": {"srd51": "en"}}))
        with mock.patch.dict(sys.modules, {"chromadb": fake}):
            index.migrate_from_chroma()
        m = self.manifest()
        self.assertEqual((m["format"], m["count"], m["source"]), (2, 3, "migrate-chroma"))
        served = store.load_build(self.s.index_dir, m["build"])
        self.assertEqual([r.id for r in served.rows], ids)  # JSONL order, not Chroma's
        np.testing.assert_allclose(served.vectors, vectors, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
