"""Atomic builds and single-version serving (TZ P02.M01.S01.T02).

The manifest is the only pointer to a build: a failure before or at the
atomic switch must leave the previous manifest byte-identical and its
build serving, a reader opened before a switch keeps its build, and the
BM25 side-index is keyed by the build version so two builds never mix.
Real files in a temp data dir; deterministic fake encoder; no models.
"""

import json
import unittest
from unittest import mock

import numpy as np

from basilisk import index, retrieve, store
from tests.test_store import DataDirCase, fake_encode


class ManifestAtomicityTest(DataDirCase):
    def build_ids(self, build):
        path = store.build_dir(self.s.index_dir, build) / store.CHUNKS_FILE
        return [json.loads(line)["id"]
                for line in path.read_text(encoding="utf-8").splitlines()]

    def served_ids(self):
        return [h["id"] for h in retrieve.search("grapple", k=50)]

    def test_encoder_failure_keeps_the_manifest_bytes_and_old_build(self):
        # Arrange: a live index and a second book the encoder will choke on.
        book = self.book("srd51", 4)
        old_build = index.build_index(book)
        old_ids = self.build_ids(old_build)
        before = self.s.meta_path.read_bytes()

        def flaky(texts):
            if any("phb" in text for text in texts):
                raise RuntimeError("encoder crashed mid-build")
            return fake_encode(texts)

        # Act: the second book fails after the first book was encoded.
        with mock.patch.object(index, "load_encoder",
                               lambda name=None: (flaky, flaky)), \
                self.assertRaises(RuntimeError):
            index.build_index([book, self.book("phb", 3)])

        # Assert: no manifest write, and the old build is what disk serves.
        self.assertEqual(self.s.meta_path.read_bytes(), before)
        self.assertEqual(self.manifest()["build"], old_build)
        store.clear_cache()
        self.assertEqual(set(self.served_ids()), set(old_ids))
        self.assertEqual(len(self.served_ids()), 4)

    def test_activate_failure_keeps_the_old_manifest_and_build_serving(self):
        # Arrange: a live build and a new build that will fail at the switch.
        old_build = index.build_index(self.book("srd51", 4))
        old_ids = self.build_ids(old_build)
        before = self.s.meta_path.read_bytes()

        # Act: the build is written, then the pointer swap raises.
        with mock.patch.object(index, "activate",
                               side_effect=RuntimeError("disk full")), \
                self.assertRaises(RuntimeError):
            index.build_index(self.book("phb", 3))

        # Assert: meta.json still names the old build; no promotion happened.
        self.assertEqual(self.s.meta_path.read_bytes(), before)
        self.assertEqual(self.manifest()["build"], old_build)
        self.assertEqual(set(self.manifest()["chunk_ids"]), set(old_ids))
        store.clear_cache()
        self.assertEqual(set(self.served_ids()), set(old_ids))
        self.assertEqual(len(self.served_ids()), 4)

    def test_reader_opened_before_the_switch_keeps_the_old_build(self):
        # Arrange: hold a store reference, then successfully switch builds.
        old_build = index.build_index(self.book("srd51", 4))
        reader = store.open_store(self.s.index_dir, self.s.meta_path)
        old_ids = [row.id for row in reader.rows]
        old_vectors = reader.vectors.copy()

        new_build = index.build_index(self.book("phb", 3))
        manifest = self.manifest()
        self.assertEqual(manifest["build"], new_build)
        self.assertNotEqual(new_build, old_build)

        # Assert: the held reader is unchanged (old rows, old vectors).
        self.assertEqual(reader.version, old_build)
        self.assertEqual([row.id for row in reader.rows], old_ids)
        np.testing.assert_array_equal(reader.vectors, old_vectors)

        # Assert: a fresh open (and one after clear_cache) sees the new build.
        fresh = store.open_store(self.s.index_dir, self.s.meta_path)
        self.assertEqual(fresh.version, new_build)
        self.assertEqual([row.id for row in fresh.rows], manifest["chunk_ids"])

        store.clear_cache()
        after_clear = store.open_store(self.s.index_dir, self.s.meta_path)
        self.assertEqual(after_clear.version, new_build)
        self.assertEqual([row.id for row in after_clear.rows],
                         manifest["chunk_ids"])

    def test_bm25_cache_is_keyed_by_build_version_and_pools_never_mix(self):
        # Arrange: warm the BM25 side-index for the old build.
        old_build = index.build_index(self.book("srd51", 4))
        old_ids = set(self.build_ids(old_build))
        _, old_pool, old_pool_ids = retrieve._bm25_for_system("dnd-5e")
        self.assertEqual(set(old_pool_ids), old_ids)
        self.assertEqual({chunk["sourcebook"] for chunk in old_pool},
                         {"srd51"})

        # Act: switch to a build whose chunk ids are disjoint.
        new_build = index.build_index(self.book("phb", 3))
        new_ids = set(self.build_ids(new_build))
        self.assertTrue(old_ids.isdisjoint(new_ids))
        _, new_pool, new_pool_ids = retrieve._bm25_for_system("dnd-5e")

        # Assert: the same filter now uses the new build's own pool only.
        self.assertEqual(set(new_pool_ids), new_ids)
        self.assertTrue(set(new_pool_ids).isdisjoint(old_ids))
        self.assertEqual([chunk["sourcebook"] for chunk in new_pool],
                         ["phb"] * 3)

        # Assert: the cache holds one entry per build version, not a stale mix.
        keys = retrieve._BM25_CACHE.snapshot_keys()
        self.assertIn((None, "dnd-5e", None, False, old_build), keys)
        self.assertIn((None, "dnd-5e", None, False, new_build), keys)
        self.assertEqual(len(keys), 2)

        # Assert: fused results come from one build, never a mixture.
        hits = retrieve.hybrid_search("grapple", k=10, system="dnd-5e")
        hit_ids = {hit["id"] for hit in hits}
        self.assertTrue(hit_ids)
        self.assertTrue(hit_ids.issubset(new_ids))
        self.assertTrue(hit_ids.isdisjoint(old_ids))

    def test_hybrid_search_pins_one_build_across_vector_and_bm25(self):
        # Arrange: a live build and a rebuild that lands mid-query, after
        # the vector half has already read the old build.
        old_build = index.build_index(self.book("srd51", 4))
        old_ids = set(self.build_ids(old_build))
        real_bm25 = retrieve._bm25_for_system
        switched = []

        def switch_then_bm25(*args, **kwargs):
            if not switched:
                switched.append(index.build_index(self.book("phb", 3)))
            return real_bm25(*args, **kwargs)

        # Act: the switch happens between the vector and BM25 halves.
        with mock.patch.object(retrieve, "_bm25_for_system", switch_then_bm25):
            # "1" matches only one doc of each build, so BM25 has a real
            # ranking instead of degrading to the vector half on zero
            # variance (all docs contain "grapple" equally often).
            hits = retrieve.hybrid_search("grapple 1", k=20, system="dnd-5e")

        # Assert: one build, whichever it is — no old/new mixture.
        self.assertTrue(switched)
        new_ids = set(self.build_ids(switched[0]))
        hit_ids = {hit["id"] for hit in hits}
        self.assertTrue(hit_ids)
        self.assertFalse(hit_ids & old_ids and hit_ids & new_ids)
        self.assertTrue(hit_ids <= old_ids or hit_ids <= new_ids)


if __name__ == "__main__":
    unittest.main()
