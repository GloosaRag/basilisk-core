"""Text provider port contract (T01): every declared adapter passes the
same ask/stream/timeout/usage/cancellation/safe-error tests, and a request
for a capability the adapter does not declare is refused before any SDK
call. Provider SDKs are faked — no network, no paid calls.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm
from basilisk.credentials import Credentials

MESSAGES = [{"role": "system", "content": "S"},
            {"role": "user", "content": "U"}]


def usage(i, o):
    return types.SimpleNamespace(prompt_token_count=i, candidates_token_count=o)


# ------------------------------------------------------------------ fakes
def gemini(rec, fail=False):
    class Models:
        def generate_content(self, **kw):
            rec.setdefault("calls", []).append(kw)
            if fail:
                raise RuntimeError("gemini failed with key secret-123")
            return types.SimpleNamespace(text="whole", usage_metadata=usage(12, 3))

        def generate_content_stream(self, **kw):
            rec.setdefault("calls", []).append(kw)

            def chunks():
                try:
                    yield types.SimpleNamespace(text="Gra", usage_metadata=usage(12, 1))
                    if fail:
                        raise RuntimeError("stream failed with key secret-123")
                    yield types.SimpleNamespace(text="pple", usage_metadata=usage(12, 2))
                finally:
                    rec["closed"] = True
            return chunks()

    class Client:
        def __init__(self, api_key, http_options=None):
            rec.setdefault("clients", []).append(http_options)
            self.models = Models()

    genai = types.SimpleNamespace(Client=Client, types=types.SimpleNamespace(
        GenerateContentConfig=lambda **kw: kw, HttpOptions=lambda **kw: kw))
    google = types.ModuleType("google")
    google.genai = genai
    return {"google": google, "google.genai": genai}


def openai(rec, fail=False, raise_in_client=False):
    def event(text=None, u=None):
        choices = [] if text is None else [types.SimpleNamespace(
            delta=types.SimpleNamespace(content=text))]
        return types.SimpleNamespace(choices=choices, usage=u)

    def stream_events():
        try:
            yield event("Ath")
            if fail:
                raise RuntimeError("openai failed with key secret-123")
            yield event("letics")
            yield event(u=types.SimpleNamespace(prompt_tokens=20, completion_tokens=2))
        finally:
            rec["closed"] = True

    class Completions:
        def create(self, **kw):
            rec.setdefault("calls", []).append(kw)
            if kw.get("stream"):
                return stream_events()
            if fail:
                raise RuntimeError("openai failed with key secret-123")
            msg = types.SimpleNamespace(content="whole")
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=msg)],
                usage=types.SimpleNamespace(prompt_tokens=20, completion_tokens=4))

    class OpenAI:
        def __init__(self, base_url, api_key, timeout, max_retries):
            if raise_in_client:
                raise RuntimeError("client build failed with key secret-123")
            rec.setdefault("clients", []).append(
                {"base_url": base_url, "timeout": timeout})
            self.chat = types.SimpleNamespace(completions=Completions())

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    return {"openai": module}


def anthropic(rec, fail=False):
    class MessageStream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            rec["closed"] = True

        @property
        def text_stream(self):
            try:
                yield "Gra"
                if fail:
                    raise RuntimeError("anthropic failed with key secret-123")
                yield "pple"
            finally:
                rec["stream_closed"] = True

        def get_final_message(self):
            return types.SimpleNamespace(usage=types.SimpleNamespace(
                input_tokens=12, output_tokens=2))

    class Messages:
        def create(self, **kw):
            rec.setdefault("calls", []).append(kw)
            if fail:
                raise RuntimeError("anthropic failed with key secret-123")
            return types.SimpleNamespace(
                content=[types.SimpleNamespace(type="text", text="whole")],
                usage=types.SimpleNamespace(input_tokens=12, output_tokens=3))

        def stream(self, **kw):
            rec.setdefault("calls", []).append(kw)
            return MessageStream()

    class Anthropic:
        def __init__(self, api_key, timeout, max_retries):
            rec.setdefault("clients", []).append(timeout)
            self.messages = Messages()

    module = types.ModuleType("anthropic")
    module.Anthropic = Anthropic
    return {"anthropic": module}


# --------------------------------------------------------------- contract
class ContractMixin:
    def setUp(self):
        llm._clients.clear()
        self.addCleanup(llm._clients.clear)

    def provider(self, rec):
        raise NotImplementedError

    def fake(self, rec, **kw):
        raise NotImplementedError

    def test_completion_reports_usage(self):
        rec = {}
        with patch.dict(sys.modules, self.fake(rec)):
            out = self.provider(rec).generate(MESSAGES)
        self.assertEqual(out.text, "whole")
        self.assertIsNotNone(out.usage)

    stream_text = "Grapple"

    def test_stream_reports_final_usage(self):
        rec = {}
        with patch.dict(sys.modules, self.fake(rec)):
            out = list(self.provider(rec).generate(MESSAGES, stream=True))
        self.assertEqual("".join(d.text for d in out), self.stream_text)
        self.assertIsNotNone(out[-1].usage)

    def test_timeout_reaches_the_client(self):
        rec = {}
        with patch.dict(sys.modules, self.fake(rec)):
            self.provider(rec).generate(MESSAGES, timeout=7.0)
        self.assertRegex(str(rec["calls"]) + str(rec["clients"]),
                         r"7\.0|7000")

    def test_closing_the_stream_stops_the_provider(self):
        rec = {}
        with patch.dict(sys.modules, self.fake(rec)):
            stream = self.provider(rec).generate(MESSAGES, stream=True)
            next(stream)
            stream.close()
        self.assertTrue(rec.get("closed"), "the provider stream was not closed")

    def test_sdk_failure_is_safe(self):
        rec = {}
        with patch.dict(sys.modules, self.fake(rec, fail=True)):
            with self.assertRaises(llm.ProviderCallError) as cm:
                self.provider(rec).generate(MESSAGES)
        self.assertNotIn("secret-123", str(cm.exception))
        self.assertIsNone(cm.exception.__cause__)

    def test_stream_failure_is_safe(self):
        rec = {}
        with patch.dict(sys.modules, self.fake(rec, fail=True)):
            with self.assertRaises(llm.ProviderCallError) as cm:
                list(self.provider(rec).generate(MESSAGES, stream=True))
        self.assertNotIn("secret-123", str(cm.exception))


class GeminiContract(ContractMixin, unittest.TestCase):
    def provider(self, rec):
        return llm.GeminiProvider(api_key="k")

    def fake(self, rec, **kw):
        return gemini(rec, **kw)


class GroqContract(ContractMixin, unittest.TestCase):
    stream_text = "Athletics"

    def provider(self, rec):
        return llm.GroqProvider(api_key="k")

    def fake(self, rec, **kw):
        return openai(rec, **kw)


class OpenAIContract(ContractMixin, unittest.TestCase):
    stream_text = "Athletics"

    def provider(self, rec):
        return llm.OpenAICompatibleProvider(
            api_key="k", model="vendor/model-1", base_url="https://llm.example/v1")

    def fake(self, rec, **kw):
        return openai(rec, **kw)


class AnthropicContract(ContractMixin, unittest.TestCase):
    def provider(self, rec):
        return llm.AnthropicProvider(api_key="k", model="vendor/model-1")

    def fake(self, rec, **kw):
        return anthropic(rec, **kw)


class CapabilityTest(unittest.TestCase):
    def test_unknown_capability_is_refused_before_the_call(self):
        rec = {}
        with patch.dict(sys.modules, anthropic(rec)):
            with self.assertRaises(llm.UnsupportedCapabilityError):
                llm.AnthropicProvider(api_key="k", model="m").generate(
                    MESSAGES, schema={"type": "object"})
        self.assertEqual(rec.get("calls"), None)  # no SDK call happened

    def test_declared_capabilities_are_honoured(self):
        rec = {}
        with patch.dict(sys.modules, openai(rec)):
            llm.OpenAICompatibleProvider(
                api_key="k", model="m", base_url="https://x/v1").generate(
                    MESSAGES, schema={"type": "object"})
        self.assertEqual(rec["calls"][0]["response_format"]["type"], "json_schema")

    def test_missing_model_fails_before_the_call(self):
        rec = {}
        with patch.dict(sys.modules, anthropic(rec)), patch.dict(
                "os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                llm.AnthropicProvider(api_key="k").generate(MESSAGES)
        self.assertEqual(rec.get("calls"), None)


class RegistryTest(unittest.TestCase):
    def test_all_declared_adapters_are_reachable_by_name(self):
        keys = Credentials(gemini="g", groq="q", anthropic="a", openai="o")
        for name in ("gemini", "groq", "anthropic", "openai"):
            self.assertIsInstance(llm.make_provider(name, keys),
                                  llm.LLMProvider)

    def test_unknown_provider_is_refused(self):
        with self.assertRaises(ValueError):
            llm.make_provider("nope", Credentials())


if __name__ == "__main__":
    unittest.main()
