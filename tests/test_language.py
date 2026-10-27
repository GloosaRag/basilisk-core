"""Query language: guarded detection, once per request (TZ C9.5).

The guards run against the real offline fast_langdetect 'lite' model;
pipeline tests use the real retrieve()/generate() with recording leaves.
"""

import unittest
from unittest.mock import patch

from pydantic import ValidationError

from basilisk import language, llm, pipeline, retrieve
from basilisk.api import AskRequest
from basilisk.language import detect_language, text_script


class GuardTest(unittest.TestCase):
    def test_d20_is_not_korean(self):
        # The raw detector says Korean at 0.998 for "d20?".
        self.assertIsNone(detect_language("d20?"))

    def test_too_few_letters_is_unknown(self):
        for text in ("AC", "hp", "???", "42", ""):
            self.assertIsNone(detect_language(text), text)

    def test_real_queries_keep_their_language(self):
        self.assertEqual(detect_language("Як працює захоплення?"), "uk")
        self.assertEqual(detect_language("Какие подклассы у жреца"), "ru")
        self.assertEqual(detect_language("how does grapple work"), "en")

    def test_script_mismatch_and_low_confidence_are_unknown(self):
        self.assertIsNone(detect_language("grapple rules", lambda t: ("ko", 0.99)))
        self.assertIsNone(detect_language("grapple rules", lambda t: ("ru", 0.99)))
        self.assertIsNone(detect_language("grapple rules", lambda t: ("en", 0.2)))
        self.assertEqual(detect_language("grapple rules", lambda t: ("en", 0.9)), "en")

    def test_detector_failure_is_unknown(self):
        def boom(text):
            raise RuntimeError("model missing")

        self.assertIsNone(detect_language("grapple rules", boom))

    def test_text_script(self):
        self.assertEqual(text_script("Як d20"), ("CYRILLIC", 3))
        self.assertEqual(text_script("Захоплення grapple")[0], "CYRILLIC")
        self.assertEqual(text_script("123 ?"), (None, 0))


class Provider(llm.LLMProvider):
    model = "fake"

    def __init__(self):
        self.prompts = []

    def complete(self, system_prompt, user_prompt):
        self.prompts.append(user_prompt)
        return "answer"


def leaves(query, k=5, **kw):
    return [{"id": f"h{i}", "text": "t", "metadata": {"sourcebook": "srd51", "page": i},
             "score": 1.0, "page": i} for i in range(k)]


class OncePerRequestTest(unittest.TestCase):
    def setUp(self):
        for target, obj, value in (("hybrid_search", pipeline, leaves),
                                   ("_sourcebooks", retrieve, lambda system=None: ["srd51"])):
            p = patch.object(obj, target, value)
            p.start()
            self.addCleanup(p.stop)

    def run_query(self, query, **opts):
        provider = Provider()
        options = pipeline.QueryOptions(use_intent=False, lang_map={"srd51": "en"},
                                        translator=type("T", (), {"translate": staticmethod(
                                            lambda t, s, d: t)})(), **opts)
        result = pipeline.run_query(query, provider, options)
        return result, provider.prompts[0]

    def test_one_detection_feeds_fanout_debug_and_prompt(self):
        calls = []

        def detector(text):
            calls.append(text)
            return ("uk", 0.99)

        with patch.object(language, "_fast_langdetect", detector):
            result, prompt = self.run_query("Як працює захоплення?")
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.query_lang, "uk")
        self.assertIn("Respond in Ukrainian", prompt)

    def test_d20_answers_in_the_default_language_not_korean(self):
        result, prompt = self.run_query("d20?")
        self.assertIsNone(result.query_lang)
        self.assertIn("Respond in English", prompt)

    def test_caller_answer_language_wins(self):
        _, prompt = self.run_query("Як працює захоплення?", answer_lang="ru")
        self.assertIn("Respond in Russian", prompt)


class AskRequestTest(unittest.TestCase):
    def test_answer_lang_is_an_iso_code(self):
        self.assertEqual(AskRequest(query="q", answer_lang="uk").answer_lang, "uk")
        with self.assertRaises(ValidationError):
            AskRequest(query="q", answer_lang="Ukrainian")


if __name__ == "__main__":
    unittest.main()
