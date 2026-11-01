"""Index manifest payload guards (TZ P02.M01.S01.T02).

Pure functions only: no store, no encoder, no network. The new keys are
additive; the v1/eval fingerprint keys keep their meaning.
"""

import copy
import hashlib
import json
import sys
import types
import unittest
from unittest import mock

from basilisk import index, ingest, ocr, store
from basilisk.store import MANIFEST_FORMAT, Row
from tests.test_incremental_index import doc_chunks
from tests.test_store import DIM, DataDirCase, fake_encode

OLD_KEYS = ("format", "build", "books", "model", "dim", "count",
            "languages", "documents", "adapters", "built_at", "source")
NEW_KEYS = ("manifest_schema", "corpus_revision", "content_hash",
            "chunk_ids", "parser", "chunker", "embedding", "chunk_schema",
            "index_manifest_id")


def rows(*pairs):
    return [Row(chunk_id, text, {}) for chunk_id, text in pairs]


def make_manifest(**overrides):
    kw = dict(build_id="build-1", books=["processed/book.jsonl"],
              model="intfloat/multilingual-e5-small", dim=384, count=2,
              languages={"book": "en"}, source="encode",
              documents=None, rows=rows(("a", "alpha"), ("b", "beta")))
    kw.update(overrides)
    return index._manifest(**kw)


class ManifestPayloadTest(unittest.TestCase):
    def test_emits_new_keys_and_keeps_old_ones(self):
        m = make_manifest()

        for key in OLD_KEYS + NEW_KEYS:
            self.assertIn(key, m)

        self.assertEqual(m["format"], MANIFEST_FORMAT)
        self.assertEqual(m["build"], "build-1")
        self.assertEqual(m["books"], ["processed/book.jsonl"])
        self.assertEqual((m["model"], m["dim"], m["count"]),
                         ("intfloat/multilingual-e5-small", 384, 2))
        self.assertEqual(m["languages"], {"book": "en"})
        self.assertEqual(m["documents"], {})
        self.assertEqual(m["source"], "encode")
        self.assertIsInstance(m["adapters"], dict)
        self.assertIsInstance(m["built_at"], str)

        self.assertEqual(m["manifest_schema"], index.MANIFEST_SCHEMA)
        self.assertEqual(m["manifest_schema"], 1)
        self.assertEqual(m["chunk_ids"], ["a", "b"])
        self.assertEqual(m["chunk_schema"], ingest.CHUNK_SCHEMA)
        self.assertEqual(m["parser"], {
            "version": ingest.PARSER_VERSION,
            "bbox_convention": ingest.BBOX_CONVENTION})
        self.assertEqual(m["chunker"], {
            "version": "chars-800-120", "size": 800, "overlap": 120})
        self.assertEqual(m["embedding"], {
            "model": "intfloat/multilingual-e5-small", "dim": 384,
            "tokenizer": "intfloat/multilingual-e5-small",
            "backend": "sentence-transformers", "normalization": "l2",
            "query_prefix": index.E5_QUERY_PREFIX})
        self.assertEqual(m["ocr"], {
            "engine": ocr.OCR_ENGINE, "lang": ocr.OCR_LANG,
            "version": ocr.ocr_engine_version(), "dpi": 300,
            "low_score": ocr.OCR_LOW_SCORE, "low_mean": ocr.OCR_LOW_MEAN,
            "high_mean": ocr.OCR_HIGH_MEAN, "low_share": ocr.OCR_LOW_SHARE,
            "high_low_share": ocr.OCR_HIGH_LOW_SHARE,
            "min_chars": ocr.OCR_MIN_CHARS})

    def test_no_rows_mean_empty_hashes(self):
        m = make_manifest(rows=None)

        self.assertEqual(m["chunk_ids"], [])
        self.assertEqual(m["content_hash"], index._content_hash([]))
        self.assertEqual(m["corpus_revision"], index._corpus_revision([]))


class ContentHashTest(unittest.TestCase):
    def test_hand_computed_sha256(self):
        expected = hashlib.sha256(
            b"a\x1falpha\x1eb\x1fbeta\x1e").hexdigest()

        self.assertEqual(
            index._content_hash(rows(("a", "alpha"), ("b", "beta"))), expected)

    def test_row_order_changes_the_hash(self):
        self.assertNotEqual(
            index._content_hash(rows(("a", "alpha"), ("b", "beta"))),
            index._content_hash(rows(("b", "beta"), ("a", "alpha"))))

    def test_text_changes_the_hash(self):
        self.assertNotEqual(
            index._content_hash(rows(("a", "alpha"))),
            index._content_hash(rows(("a", "edited"))))


class CorpusRevisionTest(unittest.TestCase):
    def test_ignores_order_and_duplicates(self):
        self.assertEqual(
            index._corpus_revision(rows(("a", "alpha"), ("b", "beta"))),
            index._corpus_revision(rows(("b", "beta"), ("a", "alpha"),
                                        ("a", "alpha"))))
        self.assertEqual(
            index._corpus_revision(rows(("a", "alpha"), ("b", "beta"))),
            hashlib.sha256(b"a\x1falpha\x1eb\x1fbeta\x1e").hexdigest())

    def test_changed_id_or_text_changes_the_revision(self):
        base = index._corpus_revision(rows(("a", "alpha"), ("b", "beta")))
        self.assertNotEqual(
            base, index._corpus_revision(rows(("a", "alpha"), ("c", "gamma"))))
        self.assertNotEqual(
            base,
            index._corpus_revision(rows(("a", "alpha"), ("b", "edited"))))


class IndexManifestIdTest(unittest.TestCase):
    def test_stable_across_different_rows(self):
        self.assertEqual(make_manifest(rows=rows(("a", "alpha")))["index_manifest_id"],
                         make_manifest(rows=rows(("x", "x"), ("y", "y")))["index_manifest_id"])

    def test_changes_with_model_and_dim(self):
        base = make_manifest()["index_manifest_id"]

        self.assertNotEqual(base, make_manifest(model="other/model")["index_manifest_id"])
        self.assertNotEqual(base, make_manifest(dim=768)["index_manifest_id"])

    def test_changes_with_parser_chunker_and_chunk_schema(self):
        config = index._manifest_config("intfloat/multilingual-e5-small", 384)
        base = index._index_manifest_id(config)

        changed = {
            "parser": lambda c: c["parser"].__setitem__("version", "other-parser"),
            "chunker": lambda c: c["chunker"].__setitem__("version", "chars-1-0"),
            "ocr": lambda c: c["ocr"].__setitem__("engine", "other-ocr"),
            "chunk_schema": lambda c: c.__setitem__("chunk_schema", 99),
        }
        for name, mutate in changed.items():
            with self.subTest(name):
                candidate = copy.deepcopy(config)
                mutate(candidate)
                self.assertNotEqual(base, index._index_manifest_id(candidate))


class ChunkIdOrderTest(unittest.TestCase):
    def test_preserves_supplied_row_order(self):
        ids = ["z-last", "a-first", "m-middle"]

        self.assertEqual(
            make_manifest(rows=[Row(i, i, {}) for i in ids])["chunk_ids"], ids)


class ManifestIntegrationTest(DataDirCase):
    """Every build path writes the manifest that names its own build."""

    def chunk_ids(self, build=None):
        build = build or self.manifest()["build"]
        path = store.build_dir(self.s.index_dir, build) / store.CHUNKS_FILE
        return [json.loads(line)["id"]
                for line in path.read_text(encoding="utf-8").splitlines()]

    def assert_matches_build(self):
        m = self.manifest()
        build_rows = store.load_build(self.s.index_dir, m["build"]).rows
        ids = [r.id for r in build_rows]
        self.assertEqual(m["chunk_ids"], ids)
        self.assertEqual(m["count"], len(build_rows))
        self.assertEqual(m["content_hash"], index._content_hash(build_rows))
        self.assertEqual(m["corpus_revision"],
                         index._corpus_revision(build_rows))
        return m, ids

    def test_build_index_writes_the_build_row_ids(self):
        build = index.build_index([self.book("srd51"), self.book("phb", 3)])

        m, ids = self.assert_matches_build()
        self.assertEqual(m["build"], build)
        self.assertEqual(len(ids), 7)
        for key in NEW_KEYS:
            self.assertIn(key, m)

    def test_add_document_appends_its_ids(self):
        index.build_index(self.book("srd51"))
        before = self.chunk_ids()
        chunks = doc_chunks("doc-a", "a" * 64)

        index.add_document(chunks, notebook="nb-1")

        m, ids = self.assert_matches_build()
        self.assertEqual(ids[:len(before)], before)
        self.assertEqual(ids[len(before):], [c["chunk_id"] for c in chunks])
        self.assertEqual(m["count"], len(before) + len(chunks))

    def test_remove_document_drops_its_ids_and_keeps_order(self):
        index.build_index(self.book("srd51"))
        index.add_document(doc_chunks("doc-a", "a" * 64), notebook="nb-1")
        index.add_document(doc_chunks("doc-b", "b" * 64), notebook="nb-1")
        _, before = self.assert_matches_build()
        removed = {c["chunk_id"] for c in doc_chunks("doc-a", "a" * 64)}

        index.remove_document("doc-a", notebook="nb-1")

        m, ids = self.assert_matches_build()
        self.assertEqual(ids, [i for i in before if i not in removed])
        self.assertTrue(removed.isdisjoint(ids))
        self.assertEqual(m["count"], len(ids))

    def test_rebuild_of_the_same_corpus_is_stable(self):
        path = self.book("srd51")
        index.build_index(path)
        first = self.manifest()
        index.build_index(path)
        second = self.manifest()

        for key in ("content_hash", "corpus_revision", "index_manifest_id",
                    "chunk_ids"):
            self.assertEqual(first[key], second[key])

    def test_fingerprint_keys_keep_their_values(self):
        index.build_index(self.book("srd51"))

        m, ids = self.assert_matches_build()
        self.assertEqual(m["books"], ["processed/srd51.jsonl"])
        self.assertEqual(m["model"], self.s.embedding_model)
        self.assertEqual(m["count"], 4)
        self.assertEqual(len(ids), 4)
        self.assertEqual(m["dim"], DIM)

    def test_migrate_from_chroma_writes_the_fields(self):
        book = self.book("srd51", 3)
        chunks = index.load_chunks(book)
        ids = [index._chunk_doc_id(c, i) for i, c in enumerate(chunks)]
        vectors = fake_encode([c["text"] for c in chunks])
        stored = list(zip(ids, vectors.tolist(), [c["text"] for c in chunks],
                          strict=True))

        class Collection:
            def get(self, limit, offset, include):
                page = stored[offset:offset + limit]
                return {"ids": [r[0] for r in page],
                        "embeddings": [r[1] for r in page],
                        "documents": [r[2] for r in page],
                        "metadatas": [{"system": "dnd-5e", "sourcebook": "srd51",
                                       "page": 1, "page_type": "Content",
                                       "lang": "en"} for _ in page]}

        fake = types.ModuleType("chromadb")
        fake.PersistentClient = lambda path: types.SimpleNamespace(
            get_collection=lambda name: Collection())
        self.s.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.s.meta_path.write_text(json.dumps({
            "books": ["processed/srd51.jsonl"], "model": self.s.embedding_model,
            "count": 3, "languages": {"srd51": "en"}}), encoding="utf-8")

        with mock.patch.dict(sys.modules, {"chromadb": fake}):
            build = index.migrate_from_chroma()

        m, manifest_ids = self.assert_matches_build()
        self.assertEqual((m["build"], m["source"]), (build, "migrate-chroma"))
        self.assertEqual(manifest_ids, ids)


class OpenStoreManifestCheckTest(DataDirCase):
    def test_chunk_id_count_mismatch_is_refused(self):
        index.build_index(self.book("srd51"))
        m = self.manifest()
        m["chunk_ids"] = m["chunk_ids"][:-1]
        self.s.meta_path.write_text(json.dumps(m), encoding="utf-8")
        store.clear_cache()

        with self.assertRaises(store.IndexFormatError) as ctx:
            store.open_store(self.s.index_dir, self.s.meta_path)
        self.assertIn("chunk ids", str(ctx.exception))

    def test_cached_manifest_is_reused_until_cleared(self):
        index.build_index(self.book("srd51"))

        first = store.read_manifest_cached(self.s.meta_path)
        second = store.read_manifest_cached(self.s.meta_path)
        self.assertIs(first, second)

        store.clear_cache()
        self.assertIsNot(store.read_manifest_cached(self.s.meta_path), first)


if __name__ == "__main__":
    unittest.main()
