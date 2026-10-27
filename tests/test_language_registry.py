"""Language registry from the adapter (TZ C7.4, audit CORE-40).

Model pairs, stopword languages and scripts were core constants (uk/ru/en):
a new language meant a code change. An adapter now declares them; short
rule terms (AC, HP) survive translation via carry_terms. No models loaded.
"""

import dataclasses
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import language, models, retrieve, translate
from basilisk.domain import register, unregister
from toy_domain import TOY

GERMAN = dataclasses.replace(
    TOY, query_languages=("en", "de"),
    translation_models={("en", "de"): "Helsinki-NLP/opus-mt-en-de",
                        ("de", "en"): "Helsinki-NLP/opus-mt-de-en"},
    language_scripts={"eo": "latin"})


class RegistryTest(unittest.TestCase):
    def use_german(self):
        register(GERMAN)
        self.addCleanup(unregister, GERMAN.id)

    def test_a_new_pair_is_adapter_config(self):
        self.assertIsNone(translate.model_for("en", "de"))
        self.assertEqual(translate.translate_result("x", "en", "de").status,
                         "unsupported_pair")
        self.use_german()
        self.assertEqual(translate.model_for("en", "de"), "Helsinki-NLP/opus-mt-en-de")
        with mock.patch.object(translate, "_load_marianmt", return_value=None):
            self.assertEqual(translate.translate_result("x", "en", "de").status,
                             "model_unavailable")

    def test_models_pull_covers_the_new_language(self):
        self.use_german()
        specs = models.required_models({"handbuch": "de"})
        pulled = {s.pair: s.model_id for s in specs if s.kind == "translation"}
        self.assertEqual(pulled[("de", "en")], "Helsinki-NLP/opus-mt-de-en")
        self.assertEqual(pulled[("en", "de")], "Helsinki-NLP/opus-mt-en-de")

    def test_core_pairs_stay_when_no_adapter_overrides(self):
        self.assertEqual(translate.model_for("uk", "ru"), "Helsinki-NLP/opus-mt-uk-ru")

    def test_stopword_languages_follow_the_adapters(self):
        self.assertNotIn("de", retrieve._stopword_languages())
        self.use_german()
        self.assertIn("de", retrieve._stopword_languages())

    def test_german_query_is_stripped_only_once_registered(self):
        q = "Wie funktioniert der Griff"
        with mock.patch("fast_langdetect.detect_language", return_value="DE"):
            self.assertEqual(retrieve._content_words(q), q)
            self.use_german()
            self.assertNotIn("der", retrieve._content_words(q).split())

    def test_scripts_from_the_adapter(self):
        self.assertIsNone(language.expected_script("eo"))
        self.use_german()
        self.assertEqual(language.expected_script("eo"), "LATIN")
        self.assertIsNone(language.detect_language(
            "Сёлёна ваша", detector=lambda t: ("eo", 0.99)))

    def test_bad_registry_entries_fail_loudly(self):
        for bad in ({("en",): "m"}, {("en", "en"): "m"}, {("EN!", "de"): "m"},
                    {("en", "de"): ""}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dataclasses.replace(TOY, translation_models=bad)
        with self.assertRaises(ValueError):
            dataclasses.replace(TOY, language_scripts={"not a code": "LATIN"})

    def test_registry_is_frozen(self):
        with self.assertRaises(TypeError):
            GERMAN.translation_models[("en", "fr")] = "x"


class AcronymCarryTest(unittest.TestCase):
    def test_latin_acronyms_survive(self):
        out = retrieve.carry_terms("Скільки AC дає щит і скільки HP?",
                                   "How much does the shield give and how much?")
        self.assertEqual(out, "How much does the shield give and how much? AC HP")

    def test_cyrillic_acronyms_survive(self):
        out = retrieve.carry_terms("What is the КД of plate armor?",
                                   "Какой класс доспеха у латных доспехов?")
        self.assertEqual(out, "Какой класс доспеха у латных доспехов? КД")

    def test_lowercase_short_words_are_not_terms(self):
        out = retrieve.carry_terms("Як працює to hit бонус?",
                                   "How does the bonus work?")
        self.assertEqual(out, "How does the bonus work? hit")


if __name__ == "__main__":
    unittest.main()
