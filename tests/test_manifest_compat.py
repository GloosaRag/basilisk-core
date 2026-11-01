"""Old format-2 manifests stay readable (TZ P02.M01.S01.T02).

A manifest written before the provenance keys existed has no
manifest_schema/corpus_revision/content_hash/chunk_ids/parser/chunker/
embedding/chunk_schema/index_manifest_id. It must still serve: open_store,
retrieve, _read_live and add_document accept it, and the first write
retrofits the new keys without losing the old ones.

Handcrafted manifest + real build in a temp data dir; deterministic fake
encoder; no models, no network.
"""

import json
import unittest

from basilisk import index, retrieve, store
from basilisk.store import Row
from tests.test_incremental_index import doc_chunks
from tests.test_store import DIM, DataDirCase, fake_encode

OLD_KEYS = {"format", "build", "books", "model", "dim", "count",
            "languages", "documents", "adapters", "built_at", "source"}
NEW_KEYS = {"manifest_schema", "corpus_revision", "content_hash",
            "chunk_ids", "parser", "chunker", "embedding", "ocr",
            "chunk_schema", "index_manifest_id"}


class OldManifestCase(DataDirCase):
    def write_old_manifest(self, n: int = 4):
        """Write a real build and a pre-provenance format-2 manifest for it."""
        texts = ["grapple " * (i + 1) + f"rule {i}" for i in range(n - 1)]
        texts.append("fireball rule")
        rows = [Row(f"old-{i}", text,
                    {"system": "dnd-5e", "sourcebook": "srd51",
                     "page": i + 1, "page_type": "Content", "lang": "en",
                     "language": "en", "acl_scope": "library"})
                for i, text in enumerate(texts)]
        build_id = store.write_build(self.s.index_dir, rows, fake_encode(texts))
        manifest = {
            "format": 2,
            "build": build_id,
            "books": ["processed/srd51.jsonl"],
            "model": self.s.embedding_model,
            "dim": DIM,
            "count": n,
            "languages": {"srd51": "en"},
            "documents": {},
            "adapters": {},
            "built_at": "2026-10-01T00:00:00Z",
            "source": "encode",
        }
        self.s.meta_path.write_text(json.dumps(manifest), encoding="utf-8")
        store.clear_cache()
        return build_id, manifest

    def manifest(self):
        return json.loads(self.s.meta_path.read_text(encoding="utf-8"))


class OldManifestLoadTest(OldManifestCase):
    def test_open_store_returns_the_named_build(self):
        build_id, old = self.write_old_manifest()

        st = store.open_store(self.s.index_dir, self.s.meta_path,
                              expected_model=self.s.embedding_model)

        self.assertEqual(set(old), OLD_KEYS)  # truly pre-provenance
        self.assertEqual(st.version, build_id)
        self.assertEqual([r.id for r in st.rows],
                         [f"old-{i}" for i in range(4)])

    def test_search_and_hybrid_search_serve_the_old_manifest(self):
        build_id, _ = self.write_old_manifest()

        hits = retrieve.search("grapple", k=3)
        fused = retrieve.hybrid_search("grapple", k=3)

        self.assertEqual(len(hits), 3)
        self.assertEqual(len(fused), 3)
        ids = {h["id"] for h in hits + fused}
        self.assertTrue(ids)
        self.assertTrue(all(i.startswith("old-") for i in ids))
        self.assertEqual(retrieve.open_index().version, build_id)

    def test_read_live_accepts_the_old_manifest(self):
        build_id, old = self.write_old_manifest()

        manifest, live = index._read_live(self.s)

        self.assertEqual(manifest, old)
        self.assertEqual(live.version, build_id)


class OldManifestAddDocumentTest(OldManifestCase):
    def test_add_document_upgrades_the_manifest_and_keeps_old_values(self):
        build_id, old = self.write_old_manifest()

        doc = index.add_document(doc_chunks("doc-a", "a" * 64),
                                 notebook="nb-1")

        self.assertTrue(doc.created)
        m = self.manifest()
        self.assertEqual(set(m), OLD_KEYS | NEW_KEYS)
        # Old keys keep their meaning; count grows by what was added.
        self.assertEqual(m["books"], old["books"])
        self.assertEqual(m["model"], old["model"])
        self.assertEqual(m["dim"], old["dim"])
        self.assertEqual(m["languages"], {**old["languages"], "doc-a": "en"})
        self.assertEqual(m["documents"],
                         {**old["documents"], "doc-a": m["documents"]["doc-a"]})
        self.assertEqual(m["count"], old["count"] + 3)
        self.assertEqual(m["source"], "add-document")
        self.assertNotEqual(m["build"], build_id)
        # The new keys describe the build the write actually activated.
        self.assertEqual(m["manifest_schema"], index.MANIFEST_SCHEMA)
        self.assertEqual(m["count"], len(m["chunk_ids"]))
        rows = store.load_build(self.s.index_dir, m["build"]).rows
        self.assertEqual(m["content_hash"], index._content_hash(rows))
        self.assertEqual(m["corpus_revision"], index._corpus_revision(rows))
        hits = retrieve.search("grapple", k=50, notebook="nb-1")
        self.assertIn("doc-a", {h["metadata"]["sourcebook"] for h in hits})


class DropNewKeysTest(OldManifestCase):
    def test_current_manifest_without_new_keys_still_loads(self):
        index.build_index(self.book("srd51"))
        m = self.manifest()
        self.assertTrue(set(m) >= NEW_KEYS)
        for key in NEW_KEYS:
            del m[key]
        self.s.meta_path.write_text(json.dumps(m), encoding="utf-8")
        store.clear_cache()
        retrieve._BM25_CACHE.clear()

        st = store.open_store(self.s.index_dir, self.s.meta_path,
                              expected_model=self.s.embedding_model)
        manifest, live = index._read_live(self.s)
        hits = retrieve.search("grapple", k=2)

        self.assertEqual(st.version, m["build"])
        self.assertEqual(live.version, m["build"])
        self.assertEqual(set(manifest), OLD_KEYS)
        self.assertEqual(len(hits), 2)


if __name__ == "__main__":
    unittest.main()
