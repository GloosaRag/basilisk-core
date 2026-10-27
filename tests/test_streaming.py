"""Streaming answers (TZ C9.2, C10.3): providers, answer_stream, ask_stream.

Provider SDKs are faked — no network, no paid calls.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm
from basilisk.api import (
    AskRequest,
    ExecutionContext,
    MissingCredentialsError,
    Ports,
    ProviderError,
    RagEngine,
    StreamDone,
    StreamMeta,
    StreamToken,
    UnknownDomainError,
)
from basilisk.credentials import Credentials

LIBRARY = ExecutionContext.local()

CTX = [{"text": "Grappling uses Athletics.",
        "metadata": {"sourcebook": "srd51", "page": 74}}]


def fake_genai(record):
    class Models:
        def generate_content_stream(self, **kw):
            record["stream_kw"] = kw
            for t in ("Grap", None, "pling", ""):
                yield types.SimpleNamespace(text=t)

    class Client:
        def __init__(self, api_key, http_options=None):
            record["http_options"] = http_options
            self.models = Models()

    genai = types.SimpleNamespace(
        Client=Client, types=types.SimpleNamespace(
            GenerateContentConfig=lambda **kw: kw,
            HttpOptions=lambda **kw: kw))
    google = types.ModuleType("google")
    google.genai = genai
    return {"google": google, "google.genai": genai}


def fake_openai(record):
    def event(content, empty=False):
        delta = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(
            choices=[] if empty else [types.SimpleNamespace(delta=delta)])

    class Completions:
        def create(self, **kw):
            record["create_kw"] = kw
            return iter([event(None, empty=True), event("Ath"),
                         event(None), event("letics")])

    class OpenAI:
        def __init__(self, base_url, api_key, timeout, max_retries):
            record.update(timeout=timeout, max_retries=max_retries)
            self.chat = types.SimpleNamespace(completions=Completions())

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    return {"openai": module}


class Chunky(llm.LLMProvider):
    model = "chunky"

    def __init__(self, chunks=("Grappling ", "uses ", "Athletics."),
                 fail_after=None):
        self.chunks, self.fail_after = chunks, fail_after
        self.prompts, self.closed = None, False

    def complete(self, system_prompt, user_prompt):
        self.prompts = ("complete", system_prompt, user_prompt)
        return "".join(self.chunks)

    def stream(self, system_prompt, user_prompt):
        self.prompts = ("stream", system_prompt, user_prompt)
        try:
            for i, c in enumerate(self.chunks):
                if self.fail_after is not None and i == self.fail_after:
                    raise ConnectionError("upstream reset")
                yield c
        finally:
            self.closed = True


class ProviderStreamTest(unittest.TestCase):
    def test_gemini_streams_text_chunks_with_timeout(self):
        rec = {}
        with patch.dict(sys.modules, fake_genai(rec)):
            chunks = list(llm.GeminiProvider(api_key="k").stream("s", "u"))
        self.assertEqual(chunks, ["Grap", "pling"])
        self.assertEqual(rec["http_options"], {"timeout": 60000})
        self.assertEqual(rec["stream_kw"]["contents"], "u")

    def test_groq_streams_deltas_with_timeout(self):
        rec = {}
        with patch.dict(sys.modules, fake_openai(rec)):
            chunks = list(llm.GroqProvider(api_key="k").stream("s", "u"))
        self.assertEqual(chunks, ["Ath", "letics"])
        self.assertEqual((rec["timeout"], rec["max_retries"]), (60.0, 1))
        self.assertTrue(rec["create_kw"]["stream"])

    def test_default_stream_is_complete_in_one_chunk(self):
        class Plain(llm.LLMProvider):
            def complete(self, system_prompt, user_prompt):
                return "whole answer"

        self.assertEqual(list(Plain().stream("s", "u")), ["whole answer"])


class AnswerStreamTest(unittest.TestCase):
    def test_same_prompt_and_text_as_answer(self):
        a, b = Chunky(), Chunky()
        whole = llm.answer("How does grappling work?", CTX, a)
        streamed = "".join(llm.answer_stream("How does grappling work?",
                                             CTX, b))
        self.assertEqual(whole, streamed)
        self.assertEqual(a.prompts[1:], b.prompts[1:])
        self.assertEqual(b.prompts[0], "stream")

    def test_empty_stream_raises(self):
        with self.assertRaisesRegex(RuntimeError, "no content"):
            list(llm.answer_stream("q", CTX, Chunky(chunks=("", "  "))))


def engine(seen=None):
    def fanout(query, **kw):
        if seen is not None:
            seen["called"] = True
        return [dict(CTX[0], id="srd51-p74-0", score=0.9)]

    return RagEngine(ports=Ports(fanout_fn=fanout,
                                 query_lang_detect_fn=lambda q: "en"))


class AskStreamTest(unittest.TestCase):
    def req(self, **kw):
        return AskRequest(query="How does grappling work?", use_intent=False,
                          **kw)

    def test_event_order_and_done_matches_tokens(self):
        events = list(engine().ask_stream(self.req(), Credentials(),
                                          provider=Chunky(), context=LIBRARY))
        self.assertIsInstance(events[0], StreamMeta)
        self.assertEqual(events[0].result.hits[0].source, "srd51")
        tokens = [e.text for e in events if isinstance(e, StreamToken)]
        self.assertEqual(tokens, ["Grappling ", "uses ", "Athletics."])
        done = events[-1]
        self.assertIsInstance(done, StreamDone)
        self.assertEqual(done.result.answer, "".join(tokens))
        self.assertEqual(done.result.model, "chunky")

    def test_errors_before_streaming_starts(self):
        seen = {}
        with self.assertRaises(MissingCredentialsError):
            engine(seen).ask_stream(self.req(provider="groq"), Credentials(), context=LIBRARY)
        with self.assertRaises(UnknownDomainError):
            engine(seen).ask_stream(self.req(domain="nope"), Credentials(),
                                    provider=Chunky(), context=LIBRARY)
        self.assertEqual(seen, {})  # no retrieval happened

    def test_provider_failure_mid_stream_is_provider_error(self):
        stream = engine().ask_stream(self.req(), Credentials(),
                                     provider=Chunky(fail_after=1), context=LIBRARY)
        self.assertIsInstance(next(stream), StreamMeta)
        self.assertEqual(next(stream).text, "Grappling ")
        with self.assertRaises(ProviderError):
            next(stream)

    def test_closing_early_closes_the_provider_stream(self):
        provider = Chunky()
        stream = engine().ask_stream(self.req(), Credentials(),
                                     provider=provider, context=LIBRARY)
        next(stream), next(stream)
        stream.close()
        self.assertTrue(provider.closed)


if __name__ == "__main__":
    unittest.main()
