"""Adding and removing one document without a rebuild (TZ A4.2).

A new build is the live one plus or minus one document: nothing else is
re-encoded, the same bytes in the same notebook are a no-op, a failure
leaves the previous build serving, concurrent writers never lose a
document, and a full `build_index` rebuild carries added documents over.
Real files in a temp data dir; deterministic fake encoder; no models.
"""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from basilisk import index, retrieve, settings, store
from basilisk.settings import Settings
from basilisk.store import IndexFormatError

DIM = 8


def fake_encode(texts):
    out = []
    for t in texts:
        rng = np.random.default_rng(abs(hash(t)) % (2**32))
        v = rng.standard_normal(DIM).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return np.array(out).reshape(len(texts), DIM)


def doc_chunks(doc_id, sha, n=3, word="grapple"):
    return [{"text": f"{doc_id} {word} rule {i}", "system": "dnd-5e",
             "sourcebook": doc_id, "page": i, "page_type": "Content",
             "doc_id": doc_id, "doc_sha256": sha,
             "chunk_id": f"{doc_id}-p{i}-{sha[:6]}"} for i in range(n)]


class DocumentsCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Settings(data_dir=Path(tmp.name) / "data")
        self.s.processed_dir.mkdir(parents=True)
        self.encoded = []

        def encode(texts):
            self.encoded.extend(texts)
            return fake_encode(texts)

        for target, value in (
                ("load_encoder", lambda name=None: (encode, encode)),
                ("detect_book_language", lambda chunks, fn=None: "en"),
                ("ensure_translation_packs", lambda m, ensure_fn=None: {})):
            p = mock.patch.object(index, target, value)
            p.start()
            self.addCleanup(p.stop)
        ctx = settings.override(self.s)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        store.clear_cache()
        self.addCleanup(store.clear_cache)
        retrieve._BM25_CACHE.clear()
        self.addCleanup(retrieve._BM25_CACHE.clear)

    def library(self, name="srd51", n=4):
        path = self.s.processed_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({"text": f"{name} grapple rule {i}",
                                    "system": "dnd-5e", "sourcebook": name,
                                    "page": i}) + "\n")
        index.build_index(path)
        return path

    def manifest(self):
        return json.loads(self.s.meta_path.read_text(encoding="utf-8"))

    def live(self):
        return retrieve.open_index()

    def books(self, notebook):
        return {h["metadata"]["sourcebook"]
                for h in retrieve.search("grapple", k=50, notebook=notebook)}


class AddDocumentTest(DocumentsCase):
    def test_adds_only_the_new_chunks_and_keeps_the_library_bytes(self):
        self.library()
        before = self.live()
        lib_vectors = before.vectors.copy()
        self.encoded.clear()
        doc = index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        self.assertTrue(doc.created)
        self.assertEqual((doc.doc_id, doc.notebook, doc.chunks, doc.lang),
                         ("doc-a", "nb-1", 3, "en"))
        self.assertEqual(len(self.encoded), 3)  # nothing else re-encoded
        after = self.live()
        self.assertNotEqual(after.version, before.version)
        np.testing.assert_array_equal(after.vectors[:4], lib_vectors)
        m = self.manifest()
        self.assertEqual(m["count"], 7)
        self.assertEqual(m["languages"]["doc-a"], "en")
        self.assertEqual(m["documents"]["doc-a"]["notebook"], "nb-1")
        self.assertEqual(len(m["books"]), 1)  # the library list is unchanged
        self.assertEqual(self.books("nb-1"), {"doc-a"})
        self.assertEqual(self.books(None), {"srd51"})

    def test_live_vectors_are_copied_bytewise_never_renormalized(self):
        # Rows off unit length by float noise: normalizing them again on
        # every add/remove drifted them (seen as a 1-ulp flaky diff).
        self.library()
        live = self.live()
        noisy = (live.vectors * np.float32(1 + 3e-7)).astype(np.float32)
        build = store.write_build(self.s.index_dir, live.rows, noisy)
        m = self.manifest()
        m["build"] = build
        store.activate(self.s.meta_path, m)
        store.clear_cache()
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        self.assertEqual(self.live().vectors[:4].tobytes(), noisy.tobytes())
        index.remove_document("doc-a", notebook="nb-1")
        self.assertEqual(self.live().vectors.tobytes(), noisy.tobytes())

    def test_same_bytes_in_the_same_notebook_is_a_no_op(self):
        self.library()
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        build = self.manifest()["build"]
        self.encoded.clear()
        again = index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        self.assertFalse(again.created)
        self.assertEqual(again.doc_id, "doc-a")
        self.assertEqual(self.encoded, [])
        self.assertEqual(self.manifest()["build"], build)

    def test_same_bytes_in_another_notebook_is_a_second_copy(self):
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        index.add_document(doc_chunks("doc-b", "a" * 64), notebook="nb-2")
        self.assertEqual(self.books("nb-1"), {"doc-a"})
        self.assertEqual(self.books("nb-2"), {"doc-b"})

    def test_doc_id_must_be_unique_in_the_whole_index(self):
        self.library("srd51")
        for doc_id, notebook in (("srd51", "nb-1"), ("doc-a", "nb-2")):
            if doc_id == "doc-a":
                index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
            with self.subTest(doc_id=doc_id), self.assertRaises(ValueError):
                index.add_document(doc_chunks(doc_id, "f" * 64), notebook=notebook)

    def test_chunks_must_describe_one_document(self):
        mixed = doc_chunks("doc-a", "a" * 64) + doc_chunks("doc-b", "b" * 64)
        no_sha = [{k: v for k, v in c.items() if k != "doc_sha256"}
                  for c in doc_chunks("doc-a", "a" * 64)]
        for bad in ([], mixed, no_sha):
            with self.assertRaises(ValueError):
                index.add_document(bad, notebook="nb-1")
        self.assertFalse(self.s.meta_path.exists())

    def test_first_document_creates_the_index(self):
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        self.assertEqual(self.manifest()["books"], [])
        self.assertEqual(self.books("nb-1"), {"doc-a"})
        self.assertEqual(self.books(None), set())

    def test_failed_encoding_leaves_the_previous_build_serving(self):
        self.library()
        build = self.manifest()["build"]

        def boom(texts):
            raise RuntimeError("encoder down")

        with mock.patch.object(index, "load_encoder", lambda name=None: (boom, boom)), \
                self.assertRaises(RuntimeError):
            index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        self.assertEqual(self.manifest()["build"], build)
        self.assertNotIn("doc-a", self.manifest()["documents"])

    def test_index_of_another_model_is_refused(self):
        self.library()
        m = self.manifest()
        m["model"] = "other/model"
        self.s.meta_path.write_text(json.dumps(m), encoding="utf-8")
        with self.assertRaises(IndexFormatError):
            index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")

    def test_concurrent_writers_never_lose_a_document(self):
        self.library()
        errors = []

        def add(i):
            try:
                index.add_document(doc_chunks(f"doc-{i}", f"{i:064d}"),
                                   notebook="nb-1")
            except Exception as e:  # pragma: no cover - reported below
                errors.append(e)

        threads = [threading.Thread(target=add, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(self.manifest()["documents"]), 6)
        self.assertEqual(self.manifest()["count"], 4 + 6 * 3)
        self.assertEqual(self.books("nb-1"), {f"doc-{i}" for i in range(6)})


class RemoveDocumentTest(DocumentsCase):
    def test_removes_only_that_document(self):
        self.library()
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        index.add_document(doc_chunks("doc-b", "b" * 64), notebook="nb-1")
        self.encoded.clear()
        self.assertTrue(index.remove_document("doc-a", notebook="nb-1"))
        self.assertEqual(self.encoded, [])
        self.assertEqual(self.books("nb-1"), {"doc-b"})
        self.assertEqual(self.books(None), {"srd51"})
        m = self.manifest()
        self.assertNotIn("doc-a", m["documents"])
        self.assertNotIn("doc-a", m["languages"])
        self.assertEqual(m["count"], 7)

    def test_never_touches_another_scope(self):
        self.library("srd51")
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        build = self.manifest()["build"]
        for doc_id, notebook in (("doc-a", "nb-2"), ("doc-a", None),
                                 ("srd51", None), ("missing", "nb-1")):
            with self.subTest(doc_id=doc_id, notebook=notebook):
                self.assertFalse(index.remove_document(doc_id, notebook=notebook))
        self.assertEqual(self.manifest()["build"], build)

    def test_removing_the_last_document_leaves_an_empty_index(self):
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        self.assertTrue(index.remove_document("doc-a", notebook="nb-1"))
        self.assertEqual(self.manifest()["count"], 0)
        self.assertEqual(self.books("nb-1"), set())
        self.assertEqual(retrieve.hybrid_search("grapple", k=5, notebook="nb-1"), [])

    def test_no_index_is_nothing_to_remove(self):
        self.assertFalse(index.remove_document("doc-a", notebook="nb-1"))


class ListAndRebuildTest(DocumentsCase):
    def test_list_is_per_notebook_in_added_order(self):
        index.add_document(doc_chunks("doc-b", "b" * 64), notebook="nb-1")
        index.add_document(doc_chunks("doc-c", "c" * 64), notebook="nb-2")
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        self.assertEqual([d.doc_id for d in index.list_documents("nb-1")],
                         ["doc-b", "doc-a"])
        self.assertEqual([d.doc_id for d in index.list_documents("nb-2")], ["doc-c"])
        self.assertEqual(index.list_documents("nb-3"), [])

    def test_list_without_an_index_is_empty(self):
        self.assertEqual(index.list_documents("nb-1"), [])

    def test_full_rebuild_carries_added_documents_without_re_encoding(self):
        path = self.library()
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        doc_vectors = self.live().vectors[4:].copy()
        self.encoded.clear()
        index.build_index(path)
        self.assertEqual(len(self.encoded), 4)  # the library book only
        self.assertEqual(self.books("nb-1"), {"doc-a"})
        self.assertIn("doc-a", self.manifest()["documents"])
        self.assertEqual(self.manifest()["languages"]["doc-a"], "en")
        np.testing.assert_array_equal(self.live().vectors[4:], doc_vectors)

    def test_rebuild_with_another_model_re_encodes_the_documents(self):
        path = self.library()
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        m = self.manifest()
        m["model"] = "old/model"
        self.s.meta_path.write_text(json.dumps(m), encoding="utf-8")
        self.encoded.clear()
        index.build_index(path)
        self.assertEqual(len(self.encoded), 4 + 3)
        self.assertEqual(self.books("nb-1"), {"doc-a"})

    def test_rebuild_refuses_a_book_that_is_also_an_added_document(self):
        index.add_document(doc_chunks("srd51", "a" * 64), notebook=None)
        build = self.manifest()["build"]
        with self.assertRaises(ValueError):
            self.library("srd51")
        self.assertEqual(self.manifest()["build"], build)


if __name__ == "__main__":
    unittest.main()
