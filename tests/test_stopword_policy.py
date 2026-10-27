"""Stopwords are a domain setting (TZ C6.7, audit CORE-38).

The vector query lost "before/after/without/no" for every domain:
"Is aspirin contraindicated before surgery or not?" searched for
"aspirin contraindicated surgery not?". New domains now strip nothing
by default; D&D keeps stripping both paths, as measured.
"""

import dataclasses
import unittest
from unittest.mock import patch

import numpy as np

from basilisk import index, retrieve
from basilisk.domain import StopwordPolicy, get_adapter, register, unregister
from toy_domain import TOY

MED_QUERY = "Is aspirin contraindicated before surgery or not?"


def fake_strip(query, keep_words=frozenset()):
    return " ".join(w for w in query.split()
                    if w.lower() not in {"is", "before", "or"})


class StopwordPolicyTest(unittest.TestCase):
    def setUp(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)
        p = patch.object(retrieve, "_content_words", side_effect=fake_strip)
        self.strip = p.start()
        self.addCleanup(p.stop)

    def use(self, policy):
        unregister(TOY.id)
        register(dataclasses.replace(TOY, stopwords=policy))

    def test_new_domains_strip_nothing_by_default(self):
        self.assertIs(TOY.stopwords, StopwordPolicy.OFF)
        for path in ("vector", "lexical"):
            self.assertEqual(
                retrieve._retrieval_text(MED_QUERY, TOY.id, path), MED_QUERY)
        self.strip.assert_not_called()

    def test_lexical_policy_strips_bm25_only(self):
        self.use(StopwordPolicy.LEXICAL)
        self.assertEqual(
            retrieve._retrieval_text(MED_QUERY, TOY.id, "vector"), MED_QUERY)
        self.assertEqual(
            retrieve._retrieval_text(MED_QUERY, TOY.id, "lexical"),
            "aspirin contraindicated surgery not?")

    def test_dnd_strips_both_paths_as_measured(self):
        self.assertIs(get_adapter("dnd-5e").stopwords, StopwordPolicy.ALL)
        for path in ("vector", "lexical"):
            self.assertNotIn(
                "before", retrieve._retrieval_text(MED_QUERY, "dnd-5e", path))

    def test_all_domains_strip_only_if_every_domain_does(self):
        # D&D (ALL) + toy (OFF): searching every domain keeps the words.
        self.assertEqual(
            retrieve._retrieval_text(MED_QUERY, None, "vector"), MED_QUERY)
        self.use(StopwordPolicy.ALL)
        self.assertNotEqual(
            retrieve._retrieval_text(MED_QUERY, None, "vector"), MED_QUERY)

    def test_vector_search_encodes_before(self):
        encoded = []

        def enc(texts):
            encoded.extend(texts)
            return np.ones((len(texts), 4), dtype=np.float32) / 2

        class Store:
            def search(self, vector, **kw):
                return []

        with patch.object(index, "load_encoder", lambda name=None: (enc, enc)), \
             patch.object(retrieve, "open_index", return_value=Store()):
            retrieve.search(MED_QUERY, k=3, system=TOY.id)
        self.assertEqual(encoded, [MED_QUERY])
        self.assertIn("before", encoded[0])

    def test_policy_accepts_its_string_value(self):
        adapter = dataclasses.replace(TOY, stopwords="lexical")
        self.assertIs(adapter.stopwords, StopwordPolicy.LEXICAL)
        with self.assertRaises(ValueError):
            dataclasses.replace(TOY, stopwords="sometimes")


if __name__ == "__main__":
    unittest.main()
