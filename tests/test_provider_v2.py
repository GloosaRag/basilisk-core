"""LLMProvider v2 (TZ C9.2, audit CORE-06): generate(messages, stream=,
max_tokens=, timeout=, schema=) -> Completion | Iterator[Delta] with usage,
SDK clients reused, the first token reaching the consumer before the
generation ends. Provider SDKs are faked — no network, no paid calls.
"""

import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm
from basilisk.api import AskRequest, ExecutionContext, Ports, RagEngine, StreamToken
from basilisk.credentials import Credentials

LIBRARY = ExecutionContext.local()

MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
CTX = [
    {
        "id": "srd51-p74-0",
        "text": "Grappling uses Athletics.",
        "score": 0.9,
        "metadata": {"sourcebook": "srd51", "page": 74},
    }
]


def gemini_usage(i, o):
    return types.SimpleNamespace(prompt_token_count=i, candidates_token_count=o)


def fake_genai(rec):
    class Models:
        def generate_content(self, **kw):
            rec["kw"] = kw
            return types.SimpleNamespace(text="whole", usage_metadata=gemini_usage(12, 3))

        def generate_content_stream(self, **kw):
            rec["kw"] = kw
            yield types.SimpleNamespace(text="Gra", usage_metadata=gemini_usage(12, 1))
            yield types.SimpleNamespace(text="pple", usage_metadata=gemini_usage(12, 2))

    class Client:
        def __init__(self, api_key, http_options=None):
            rec.setdefault("clients", []).append(http_options)
            self.models = Models()

    genai = types.SimpleNamespace(
        Client=Client,
        types=types.SimpleNamespace(
            GenerateContentConfig=lambda **kw: kw, HttpOptions=lambda **kw: kw
        ),
    )
    google = types.ModuleType("google")
    google.genai = genai
    return {"google": google, "google.genai": genai}


def openai_usage(i, o):
    return types.SimpleNamespace(prompt_tokens=i, completion_tokens=o)


def event(text=None, usage=None):
    choices = (
        [] if text is None else [types.SimpleNamespace(delta=types.SimpleNamespace(content=text))]
    )
    return types.SimpleNamespace(choices=choices, usage=usage)


def fake_openai(rec, stream_events=None):
    class Completions:
        def create(self, **kw):
            rec["kw"] = kw
            if kw.get("stream"):
                return (
                    stream_events()
                    if stream_events
                    else iter([event("Ath"), event("letics"), event(usage=openai_usage(20, 2))])
                )
            msg = types.SimpleNamespace(content="whole")
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=msg)], usage=openai_usage(20, 4)
            )

    class OpenAI:
        def __init__(self, base_url, api_key, timeout, max_retries):
            rec.setdefault("clients", []).append(api_key)
            self.chat = types.SimpleNamespace(completions=Completions())

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    return {"openai": module}


class Base(unittest.TestCase):
    def setUp(self):
        llm._clients.clear()
        self.addCleanup(llm._clients.clear)


class GeminiTest(Base):
    def test_completion_with_usage_and_options(self):
        rec = {}
        with patch.dict(sys.modules, fake_genai(rec)):
            out = llm.GeminiProvider(api_key="k").generate(
                MESSAGES, max_tokens=256, schema={"type": "object"}
            )
        self.assertEqual(out, llm.Completion("whole", llm.Usage(llm.GeminiProvider.model, 12, 3)))
        cfg = rec["kw"]["config"]
        self.assertEqual((rec["kw"]["contents"], cfg["system_instruction"]), ("U", "S"))
        self.assertEqual(cfg["max_output_tokens"], 256)
        self.assertEqual(cfg["response_mime_type"], "application/json")
        self.assertEqual(cfg["temperature"], 0.0)

    def test_stream_ends_with_the_final_usage(self):
        rec = {}
        with patch.dict(sys.modules, fake_genai(rec)):
            out = list(llm.GeminiProvider(api_key="k").generate(MESSAGES, stream=True))
        self.assertEqual([d.text for d in out], ["Gra", "pple", ""])
        self.assertEqual(out[-1].usage.output_tokens, 2)

    def test_clients_are_reused_per_key_and_timeout(self):
        rec = {}
        with patch.dict(sys.modules, fake_genai(rec)):
            p = llm.GeminiProvider(api_key="k")
            p.generate(MESSAGES)
            p.generate(MESSAGES)
            p.generate(MESSAGES, timeout=5)
            llm.GeminiProvider(api_key="other").generate(MESSAGES)
        self.assertEqual(
            rec["clients"], [{"timeout": 60000}, {"timeout": 5000}, {"timeout": 60000}]
        )

    def test_raw_keys_never_become_cache_keys(self):
        with patch.dict(sys.modules, fake_genai({})):
            llm.GeminiProvider(api_key="secret-123").generate(MESSAGES)
        self.assertNotIn("secret-123", repr(llm._clients.snapshot_keys()))


class GroqTest(Base):
    def test_completion_with_usage_and_options(self):
        rec = {}
        with patch.dict(sys.modules, fake_openai(rec)):
            out = llm.GroqProvider(api_key="k").generate(
                MESSAGES, max_tokens=64, timeout=7.0, schema={"type": "object"}
            )
        self.assertEqual(out.usage, llm.Usage(llm.GroqProvider.model, 20, 4))
        kw = rec["kw"]
        self.assertEqual((kw["messages"], kw["max_tokens"], kw["timeout"]), (MESSAGES, 64, 7.0))
        self.assertEqual(kw["response_format"]["type"], "json_schema")

    def test_stream_asks_for_usage_and_reports_it_last(self):
        rec = {}
        with patch.dict(sys.modules, fake_openai(rec)):
            out = list(llm.GroqProvider(api_key="k").generate(MESSAGES, stream=True))
        self.assertEqual([d.text for d in out], ["Ath", "letics", ""])
        self.assertEqual(out[-1].usage, llm.Usage(llm.GroqProvider.model, 20, 2))
        self.assertEqual(rec["kw"]["stream_options"], {"include_usage": True})

    def test_one_client_per_key(self):
        rec = {}
        with patch.dict(sys.modules, fake_openai(rec)):
            llm.GroqProvider(api_key="a").complete("s", "u")
            llm.GroqProvider(api_key="a").complete("s", "u")
            llm.GroqProvider(api_key="b").complete("s", "u")
        self.assertEqual(rec["clients"], ["a", "b"])


def engine():
    return RagEngine(
        ports=Ports(fanout_fn=lambda q, **kw: list(CTX), query_lang_detect_fn=lambda q: "en")
    )


class PipelineTest(Base):
    def test_first_token_reaches_the_consumer_before_generation_ends(self):
        received, ok = [], threading.Event()

        def events():
            yield event("first ")
            ok.set() if received == ["first "] else None
            yield event("second")

        with patch.dict(sys.modules, fake_openai({}, events)):
            for e in engine().ask_stream(
                AskRequest(query="q", use_intent=False, provider="groq"),
                Credentials(groq="k"),
                context=LIBRARY,
            ):
                if isinstance(e, StreamToken):
                    received.append(e.text)
        self.assertTrue(
            ok.is_set(), "second chunk was produced before the first reached the consumer"
        )

    def test_usage_reaches_diagnostics(self):
        with patch.dict(sys.modules, fake_openai({})):
            res = engine().ask(
                AskRequest(query="q", use_intent=False, provider="groq"),
                Credentials(groq="k"),
                context=LIBRARY,
            )
            done = list(
                engine().ask_stream(
                    AskRequest(query="q", use_intent=False, provider="groq"),
                    Credentials(groq="k"),
                    context=LIBRARY,
                )
            )[-1].result
        self.assertEqual(
            (res.diagnostics.usage.input_tokens, res.diagnostics.usage.output_tokens), (20, 4)
        )
        self.assertEqual(done.diagnostics.usage.output_tokens, 2)
        self.assertEqual(done.answer, "Athletics")

    def test_fakes_without_usage_report_an_estimate(self):
        class Plain(llm.LLMProvider):
            def complete(self, system_prompt, user_prompt):
                return "plain answer"

        res = engine().ask(
            AskRequest(query="q", use_intent=False),
            Credentials(),
            provider=Plain(),
            context=LIBRARY,
        )
        self.assertEqual(res.diagnostics.usage.source, "estimated")
        self.assertEqual(llm.completion(Plain(), MESSAGES).text, "plain answer")

    def test_duck_typed_v1_providers_keep_working(self):
        # 0.5.0 regression: a provider that only has complete()/stream()
        # and does not subclass LLMProvider raised AttributeError.
        class V1:
            model = "v1"

            def complete(self, system_prompt, user_prompt):
                return "Athletics [srd51, p.74]"

            def stream(self, system_prompt, user_prompt):
                yield from ("Athletics ", "[srd51, p.74]")

        self.assertEqual(llm.completion(V1(), MESSAGES).text, "Athletics [srd51, p.74]")
        self.assertEqual(
            [d.text for d in llm.deltas(V1(), MESSAGES)], ["Athletics ", "[srd51, p.74]"]
        )
        res = engine().ask(
            AskRequest(query="q", use_intent=False), Credentials(), provider=V1(), context=LIBRARY
        )
        self.assertEqual(res.answer, "Athletics [srd51, p.74]")
        done = list(
            engine().ask_stream(
                AskRequest(query="q", use_intent=False),
                Credentials(),
                provider=V1(),
                context=LIBRARY,
            )
        )[-1]
        self.assertEqual(done.result.answer, "Athletics [srd51, p.74]")

    def test_wrong_generate_shape_is_a_type_error(self):
        class Wrong(llm.LLMProvider):
            def generate(self, messages, **kw):
                return iter([]) if not kw.get("stream") else llm.Completion("x")

        with self.assertRaises(TypeError):
            llm.completion(Wrong(), MESSAGES)
        with self.assertRaises(TypeError):
            llm.deltas(Wrong(), MESSAGES)


if __name__ == "__main__":
    unittest.main()
