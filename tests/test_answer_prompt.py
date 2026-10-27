"""Unit tests for the answer prompt (llm.py) — no network, stub provider."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import llm


class StubProvider(llm.LLMProvider):
    """Captures prompts, returns canned text."""

    def __init__(self):
        self.system = None
        self.user = None

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.system = system_prompt
        self.user = user_prompt
        return "canned"


CTX = [{"text": "Life Domain grants healing.", "metadata": {
    "sourcebook": "handbook2024ru", "page": 105}}]


class AnswerPromptTest(unittest.TestCase):
    def test_list_all_asks_count_without_explicit_skips(self):
        p = StubProvider()
        llm.answer("Які підкласи є у жерця", CTX, p, list_all=True)
        self.assertIn("total count", p.user.lower())
        self.assertNotIn("skip it explicitly", p.user.lower())

    def test_plain_query_has_no_list_addon(self):
        p = StubProvider()
        llm.answer("Що дає long rest?", CTX, p, list_all=False)
        self.assertNotIn("total count", p.user.lower())

    def test_context_tagged_with_source(self):
        p = StubProvider()
        llm.answer("q", CTX, p)
        self.assertIn("[handbook2024ru, p.105]", p.user)


class LanguageInstructionTest(unittest.TestCase):
    def test_uk_query_asks_ukrainian(self):
        self.assertIn("Ukrainian",
                      llm._language_instruction("Які підкласи є у жерця"))

    def test_ru_query_asks_russian(self):
        self.assertIn("Russian",
                      llm._language_instruction("Какие подклассы у жреца"))

    def test_garbage_defaults_english_without_raising(self):
        self.assertIn("English", llm._language_instruction("???"))


class FixedProvider(llm.LLMProvider):
    """Returns a fixed completion (None/blank simulates LLM failure)."""

    def __init__(self, text):
        self.text = text

    def complete(self, system_prompt: str, user_prompt: str):
        return self.text


class AnswerEdgeCaseTest(unittest.TestCase):
    def test_empty_contexts_still_calls_provider(self):
        p = StubProvider()
        result = llm.answer("q", [], p)
        self.assertEqual(result, "canned")
        self.assertIn("CONTEXT:", p.user)

    def test_none_content_raises_runtime_error(self):
        with self.assertRaises(RuntimeError):
            llm.answer("q", CTX, FixedProvider(None))

    def test_blank_content_raises_runtime_error(self):
        with self.assertRaises(RuntimeError):
            llm.answer("q", CTX, FixedProvider("   "))


if __name__ == "__main__":
    unittest.main()
