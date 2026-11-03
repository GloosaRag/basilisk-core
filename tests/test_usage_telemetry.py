"""Cost and cache telemetry (T04).

Actual usage carries input/output/cached tokens, provider-specific fields
and says whether it is the provider's report or the core's estimate. The
ready-answer cache keys on scope/ACL/corpus, ruleset/edition, prompt,
model and locale — and is not the provider's prompt cache.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm
from basilisk._cache import KeyedCache
from basilisk.api import (
    AskRequest,
    AuthorizedCorpus,
    ExecutionContext,
    Ports,
    RagEngine,
    answer_cache_key,
)
from basilisk.credentials import Credentials
from basilisk.rulesets import RulesetRef

LIBRARY = ExecutionContext.local()
CTX = [
    {
        "id": "srd51-p74-0",
        "text": "Grappling uses Athletics.",
        "score": 0.9,
        "metadata": {"sourcebook": "srd51", "page": 74},
    }
]


class UsageTest(unittest.TestCase):
    def test_gemini_reports_cached_and_extra_tokens(self):
        meta = types.SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=2,
            cached_content_token_count=8,
            thoughts_token_count=1,
        )
        usage = llm.GeminiProvider(api_key="k")._usage(types.SimpleNamespace(usage_metadata=meta))
        self.assertEqual(usage.cached_input_tokens, 8)
        self.assertEqual(usage.extra, {"thoughts_tokens": 1})
        self.assertEqual(usage.source, "actual")

    def test_openai_reports_cached_and_reasoning_tokens(self):
        usage_obj = types.SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=2,
            prompt_tokens_details=types.SimpleNamespace(cached_tokens=6),
            completion_tokens_details=types.SimpleNamespace(reasoning_tokens=3),
        )
        usage = llm.GroqProvider(api_key="k")._usage(types.SimpleNamespace(usage=usage_obj))
        self.assertEqual(usage.cached_input_tokens, 6)
        self.assertEqual(usage.extra, {"reasoning_tokens": 3})

    def test_anthropic_reports_cache_read_and_write(self):
        usage_obj = types.SimpleNamespace(
            input_tokens=10,
            output_tokens=2,
            cache_read_input_tokens=4,
            cache_creation_input_tokens=1,
        )
        usage = llm.AnthropicProvider(api_key="k", model="m")._usage(
            types.SimpleNamespace(usage=usage_obj)
        )
        self.assertEqual(usage.cached_input_tokens, 4)
        self.assertEqual(usage.extra, {"cache_creation_input_tokens": 1})


class EstimateTest(unittest.TestCase):
    def test_a_provider_without_usage_is_an_estimate(self):
        class Plain(llm.LLMProvider):
            model = "plain"

            def complete(self, system_prompt, user_prompt):
                return "plain answer"

        engine = RagEngine(
            ports=Ports(fanout_fn=lambda q, **kw: list(CTX), query_lang_detect_fn=lambda q: "en")
        )
        res = engine.ask(
            AskRequest(query="q", use_intent=False),
            Credentials(),
            provider=Plain(),
            context=LIBRARY,
        )
        usage = res.diagnostics.usage
        self.assertEqual(usage.source, "estimated")
        self.assertGreater(usage.input_tokens, 0)
        self.assertGreater(usage.output_tokens, 0)

    def test_reported_usage_stays_actual(self):
        class Reported(llm.LLMProvider):
            model = "reported"

            def generate(self, messages, **kw):
                return llm.Completion(
                    "answer", llm.Usage("reported", 7, 3, 5, {"reasoning_tokens": 2})
                )

        engine = RagEngine(
            ports=Ports(fanout_fn=lambda q, **kw: list(CTX), query_lang_detect_fn=lambda q: "en")
        )
        res = engine.ask(
            AskRequest(query="q", use_intent=False),
            Credentials(),
            provider=Reported(),
            context=LIBRARY,
        )
        usage = res.diagnostics.usage
        self.assertEqual(
            (usage.source, usage.cached_input_tokens, usage.extra),
            ("actual", 5, {"reasoning_tokens": 2}),
        )


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.patch = patch("basilisk.api._index_version", return_value="build-1")
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def key(self, req=None, context=None, **kw):
        options = dict(provider="gemini", model="m", prompt_version="p@1", answer_lang="en")
        options.update(kw)
        return answer_cache_key(req or AskRequest(query="q"), context or LIBRARY, **options)

    def test_rights_edition_prompt_model_locale_change_the_key(self):
        base = self.key()
        other_acl = ExecutionContext.local(AuthorizedCorpus.library(sources=("other",)))
        rules = AskRequest(
            query="q", ruleset=RulesetRef(system="dnd5e", edition="2024", content_revision="r2")
        )
        self.assertNotEqual(base, self.key(context=other_acl))
        self.assertNotEqual(base, self.key(req=rules))
        self.assertNotEqual(base, self.key(prompt_version="p@2"))
        self.assertNotEqual(base, self.key(model="m2"))
        self.assertNotEqual(base, self.key(answer_lang="uk"))

    def test_an_answer_is_served_from_the_cache_without_provider_tokens(self):
        class Counting(llm.LLMProvider):
            model = "fake"

            def __init__(self):
                self.calls = 0

            def complete(self, system_prompt, user_prompt):
                self.calls += 1
                return "cached answer"

        provider = Counting()
        cache: KeyedCache[str, object] = KeyedCache()
        engine = RagEngine(
            ports=Ports(
                fanout_fn=lambda q, **kw: list(CTX),
                query_lang_detect_fn=lambda q: "en",
                answer_cache=cache,
            )
        )
        req = AskRequest(query="q", use_intent=False)
        first = engine.ask(req, Credentials(), provider=provider, context=LIBRARY)
        second = engine.ask(req, Credentials(), provider=provider, context=LIBRARY)
        self.assertEqual((first.diagnostics.cache, second.diagnostics.cache), ("miss", "hit"))
        self.assertEqual((second.provider, second.model), ("cache", "cache"))
        self.assertIsNone(second.diagnostics.usage)
        self.assertEqual(provider.calls, 1)

    def test_a_different_acl_is_a_miss(self):
        class Counting(llm.LLMProvider):
            model = "fake"

            def __init__(self):
                self.calls = 0

            def complete(self, system_prompt, user_prompt):
                self.calls += 1
                return "answer"

        provider = Counting()
        cache: KeyedCache[str, object] = KeyedCache()
        engine = RagEngine(
            ports=Ports(
                fanout_fn=lambda q, **kw: list(CTX),
                query_lang_detect_fn=lambda q: "en",
                answer_cache=cache,
            )
        )
        req = AskRequest(query="q", use_intent=False)
        engine.ask(req, Credentials(), provider=provider, context=LIBRARY)
        other = ExecutionContext.local(AuthorizedCorpus.library(sources=("b",)))
        engine.ask(req, Credentials(), provider=provider, context=other)
        self.assertEqual(provider.calls, 2)


if __name__ == "__main__":
    unittest.main()


class CacheFlagTest(unittest.TestCase):
    def test_the_flag_creates_the_cache_off_by_default(self):
        from pathlib import Path

        from basilisk.settings import Settings

        with patch("basilisk.api.get_settings",
                   return_value=Settings(data_dir=Path("/tmp"))):
            self.assertIsNone(RagEngine()._ports.answer_cache)
        with patch("basilisk.api.get_settings",
                   return_value=Settings(data_dir=Path("/tmp"),
                                         answer_cache=True)):
            self.assertIsNotNone(RagEngine()._ports.answer_cache)
