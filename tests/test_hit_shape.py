"""One Hit shape in every retrieval mode (TZ C6.5, audit CORE-37).

hybrid_search rebuilt four metadata fields by hand, so `lang` and the
schema-2 fields vanished whenever BM25 had signal. Every mode must now
return store.Hit with the store row's metadata. Real store in a temp data
dir; fake encoder and translator; no models.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from basilisk import index, pipeline, retrieve, settings, store
from basilisk.settings import Settings

WORDS = ("grapple", "shove", "stealth", "fly")


def enc(texts):
    rng = np.random.default_rng(0)
    v = rng.standard_normal((len(texts), 8)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Suffix:
    """Fake translator: a different text per target, so fan-out runs."""

    def translate(self, text, src, tgt):
        return f"{text} {tgt}"


class HitShapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.s = Settings(data_dir=Path(cls.tmp.name) / "data")
        cls.s.processed_dir.mkdir(parents=True)
        paths = []
        for book in ("srd51", "phb"):
            path = cls.s.processed_dir / f"{book}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for i, word in enumerate(WORDS):
                    f.write(json.dumps({
                        "text": f"{book} {word} rule", "system": "dnd-5e",
                        "sourcebook": book, "page": i + 1,
                        "page_label": f"p{i + 1}", "page_type": "Content",
                        "chunk_id": f"{book}-{i}", "char_start": 0,
                    }) + "\n")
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
        retrieve._BM25_CACHE.clear()
        index.build_index(paths)
        cls.rows = {r.id: r for r in retrieve.open_index().rows}

    @classmethod
    def tearDownClass(cls):
        for p in reversed(cls.patches):
            p.__exit__(None, None, None)
        store.clear_cache()
        retrieve._BM25_CACHE.clear()
        cls.tmp.cleanup()

    def modes(self):
        q = "grapple shove"
        return {
            "search": retrieve.search(q, k=4),
            "hybrid": retrieve.hybrid_search(q, k=4),
            "per_book": retrieve.per_book_search(q, k=4),
            "fanout": retrieve.fanout_search(
                q, k=4, lang_map={"srd51": "en", "phb": "ru"},
                detect_fn=lambda text: "uk", translator=Suffix()),
            "pipeline": pipeline.retrieve(q, pipeline.QueryOptions(
                use_intent=False, translator=Suffix(),
                query_lang_detect_fn=lambda text: "uk")).hits,
        }

    def test_every_mode_returns_the_same_shape_with_store_metadata(self):
        for name, hits in self.modes().items():
            with self.subTest(mode=name):
                self.assertTrue(hits)
                for h in hits:
                    self.assertEqual(set(h), set(store.Hit.__required_keys__))
                    row = self.rows[h["id"]]
                    self.assertEqual(h["text"], row.text)
                    self.assertEqual(h["metadata"], row.metadata)
                    self.assertEqual(h["page"], row.metadata["page"])
                    self.assertIn(h["score_kind"], ("cosine", "rrf"))
                    self.assertTrue(set(h["rank_sources"]) <= {"vector", "bm25"})

    def test_hybrid_keeps_lang_and_schema2_fields(self):
        hits = retrieve.hybrid_search("grapple shove", k=4)
        self.assertTrue(all(h["score_kind"] == "rrf" for h in hits))
        for h in hits:
            self.assertRegex(h["id"], r"^(srd51|phb)-\d$")  # the chunk_id
            for field in ("lang", "page_label", "char_start"):
                self.assertIn(field, h["metadata"])

    def test_rank_sources_explain_the_fused_score(self):
        for h in retrieve.hybrid_search("grapple shove", k=4):
            want = sum(1.0 / (60 + r) for r in h["rank_sources"].values())
            self.assertAlmostEqual(h["score"], want)
        self.assertTrue(any("bm25" in h["rank_sources"]
                            for h in retrieve.hybrid_search("grapple shove", k=4)))

    def test_vector_hits_rank_from_one(self):
        hits = retrieve.search("grapple", k=3)
        self.assertEqual([h["rank_sources"] for h in hits],
                         [{"vector": 1}, {"vector": 2}, {"vector": 3}])
        self.assertTrue(all(h["score_kind"] == "cosine" for h in hits))

    def test_hit_metadata_is_a_copy(self):
        h = retrieve.search("grapple", k=1)[0]
        h["metadata"]["page"] = -1
        self.assertNotEqual(self.rows[h["id"]].metadata["page"], -1)


if __name__ == "__main__":
    unittest.main()
