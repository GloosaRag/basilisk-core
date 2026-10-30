"""Versioned terminology stays retrieval-only and preserves named entities."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from basilisk.adapters.dnd5e import ADAPTER
from basilisk.api import RagEngine
from basilisk.glossary import Glossary, GlossaryTerm
from basilisk.retrieve import _retrieval_text, query_variants


class GlossaryTest(unittest.TestCase):
    def test_golden_terms_in_each_language(self):
        cases = {
            "fireball": ("Fireball", "Огненный шар", "Вогняна куля"),
            "advantage": ("Advantage", "Преимущество", "Перевага"),
            "grapple": ("grapple", "захват", "захоплення"),
        }
        for term_id, aliases in cases.items():
            for alias in aliases:
                with self.subTest(alias=alias):
                    info = RagEngine().explain_term(alias, domain="dnd-5e")
                    self.assertEqual(info.id, term_id)
                    self.assertEqual(set(info.labels), {"uk", "ru", "en"})
                    self.assertTrue(info.source)
                    self.assertEqual(info.glossary_version,
                                     ADAPTER.glossary.version)
        self.assertIsNone(RagEngine().explain_term("unknown", domain="dnd-5e"))

    def test_before_and_after_mt_protect_specific_spell(self):
        translator = Mock()
        translator.translate.side_effect = lambda text, src, tgt: text
        query = "Як працює Вогняна куля?"
        texts = query_variants(query, "uk", ["en"], translator,
                               glossary=ADAPTER.glossary)
        self.assertIn("Fireball", texts[0])
        self.assertNotIn("Вогняна куля", " ".join(
            call.args[0] for call in translator.translate.call_args_list))
        self.assertEqual(query, "Як працює Вогняна куля?")

    def test_longest_match_and_word_boundaries(self):
        g = ADAPTER.glossary
        self.assertEqual([m.term.id for m in g.matches("Delayed Blast Fireball")],
                         ["delayed-blast-fireball"])
        self.assertEqual(g.matches("disadvantage fireballish"), ())
        out = g.expand("Замедленный огненный шар", "en")
        self.assertIn("Delayed Blast Fireball", out)
        self.assertEqual([m.term.id for m in g.matches(out)],
                         ["delayed-blast-fireball", "delayed-blast-fireball"])

    def test_lexical_expansion_preserves_original(self):
        text = _retrieval_text("Вогняна куля", "dnd-5e", "lexical")
        self.assertIn("вогняна", text.lower())
        self.assertIn("fireball", text.lower())
        self.assertNotIn("firebolt", text.lower())

    def test_failing_mt_still_searches_original_and_term(self):
        translator = Mock()
        translator.translate.side_effect = RuntimeError("offline")
        out = query_variants("Як працює захоплення?", "uk", ["en"],
                             translator, glossary=ADAPTER.glossary)[0]
        self.assertIn("Як працює захоплення?", out)
        self.assertIn("grapple", out)

    def test_standard_service_failure_keeps_full_raw_query(self):
        from basilisk.translate import create_translator

        translator = create_translator(
            backend=Mock(side_effect=RuntimeError("offline")),
            glossary_key=ADAPTER.glossary.cache_key)
        raw = "Як працює захоплення?"
        out = query_variants(raw, "uk", ["en"], translator,
                             glossary=ADAPTER.glossary)[0]
        self.assertIn(raw, out)
        self.assertIn("grapple", out)

    def test_missing_model_keeps_full_raw_query(self):
        from basilisk import translate

        translator = translate.create_translator(glossary_key=ADAPTER.glossary.cache_key)
        raw = "Як працює захоплення?"
        with patch.object(translate, "_load_marianmt", return_value=None):
            out = query_variants(raw, "uk", ["en"], translator,
                                 glossary=ADAPTER.glossary)[0]
        self.assertIn(raw, out)
        self.assertIn("grapple", out)

    def test_cache_identity_contains_version_and_content(self):
        a = ADAPTER.glossary
        self.assertNotEqual(a.cache_key, replace(a, version="next").cache_key)
        self.assertNotEqual(a.cache_key, replace(a, terms=a.terms[:1]).cache_key)
        from basilisk import translate
        from tests.test_translation_service import FakeModel, FakeTokenizer

        translate.reset()
        self.addCleanup(translate.reset)
        model = FakeModel()
        with patch.object(translate, "_load_marianmt",
                          return_value=(FakeTokenizer(), model)):
            for key in (a.cache_key, a.cache_key, "next"):
                translate.translate_result("текст", "uk", "ru",
                                           glossary_key=key)
        self.assertEqual(translate.service_status().cache_misses, 2)
        self.assertEqual(translate.service_status().cache_hits, 1)

    def test_immutable_and_rejects_ambiguous_aliases(self):
        term = GlossaryTerm("a", {"en": ("one",)}, "label", "source")
        with self.assertRaises(TypeError):
            term.aliases["en"] = ("changed",)
        with self.assertRaises(ValueError):
            Glossary("1", (term, GlossaryTerm(
                "b", {"ru": ("ONE",)}, "label", "source")))

    def test_unicode_case_variants_never_break_lookup(self):
        for text in ("FİREBALL", "fıreball", "FIREBALL", "ПЕРЕВАГА"):
            self.assertTrue(ADAPTER.glossary.matches(text))
            self.assertEqual(ADAPTER.glossary.explain(text),
                             ADAPTER.glossary.matches(text)[0].term)
        for first, second in (("I", "ı"), ("i", "İ"), ("s", "ſ")):
            with self.assertRaises(ValueError):
                Glossary("1", (
                    GlossaryTerm("a", {"en": (first,)}, "label", "source"),
                    GlossaryTerm("b", {"en": (second,)}, "label", "source")))

    def test_default_service_keeps_raw_query_in_gate_and_prompt(self):
        from basilisk import pipeline, retrieve
        from tests.test_pipeline_invariants import Leaves, Provider, options

        leaves, provider = Leaves(), Provider()
        translator = Mock()
        translator.translate.side_effect = lambda text, src, tgt: f"<{tgt}> {text}"
        raw = "Як працює захоплення?"
        opts = replace(options(leaves), translator=None)
        with patch.object(retrieve, "create_translator", return_value=translator), \
                patch.object(retrieve, "_sourcebooks", return_value=["srd51"]), \
                patch.object(pipeline, "hybrid_search", leaves.search):
            pipeline.run_query(raw, provider, opts)
        self.assertIn("grapple", leaves.searches[0]["query"])
        self.assertEqual(leaves.gate_calls[0]["query"], raw)
        self.assertIn(raw, provider.prompts[0])
        self.assertNotIn("<en>", provider.prompts[0])

    def test_cancellation_between_prose_segments_propagates(self):
        from basilisk import cancel

        token = cancel.CancelToken()
        translator = Mock()

        def cancel_after_first(text, src, tgt):
            token.cancel()
            return text

        translator.translate.side_effect = cancel_after_first
        with cancel.scope(token), self.assertRaises(cancel.OperationCancelled):
            query_variants("Як Fireball працює?", "uk", ["en"],
                           translator, glossary=ADAPTER.glossary)
        self.assertEqual(translator.translate.call_count, 1)

    def test_budget_stops_between_prose_segments(self):
        now = [0.0]
        translator = Mock()

        def spend_budget(text, src, tgt):
            now[0] = 2.0
            return text

        translator.translate.side_effect = spend_budget
        raw = "Як Вогняна куля працює?"
        result = query_variants(raw, "uk", ["en"], translator,
                                glossary=ADAPTER.glossary, budget_ms=10,
                                clock=lambda: now[0])
        self.assertEqual(translator.translate.call_count, 1)
        self.assertIn(raw, result[0])
        self.assertIn("Fireball", result[0])


if __name__ == "__main__":
    unittest.main()
