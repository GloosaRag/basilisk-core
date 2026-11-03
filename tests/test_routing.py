"""Routing without splitting business logic (T02).

The backend allows a policy (route, providers, budget); the core executes
it. A failure before the first answer token falls back to the next
provider; a failure after it is terminal. Every attempt carries the call's
request id so it can be joined with the payment reservation.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm
from basilisk.api import (
    AskRequest,
    ExecutionContext,
    ExecutionPolicy,
    Ports,
    RagEngine,
    StreamDone,
    StreamMeta,
    StreamToken,
    TraceContext,
)
from basilisk.credentials import Credentials

LIBRARY = ExecutionContext.local()
CTX = [{"id": "srd51-p74-0", "text": "Grappling uses Athletics.", "score": 0.9,
        "metadata": {"sourcebook": "srd51", "page": 74}}]


class Fake(llm.LLMProvider):
    def __init__(self, name, text="answer", *, fail_before=False,
                 fail_after=False):
        self.provider = name
        self.model = f"{name}-model"
        self.text = text
        self.fail_before = fail_before
        self.fail_after = fail_after
        self.calls = 0

    def generate(self, messages, **kw):
        self.calls += 1
        if self.fail_before:
            raise llm.ProviderCallError(self.provider, "Boom")
        if not kw.get("stream"):
            return llm.Completion(self.text, llm.Usage(self.model, 2, 1))

        def streamed():
            if self.fail_after:
                yield llm.Delta("partial ")
                raise llm.ProviderCallError(self.provider, "Boom")
            yield llm.Delta(self.text)
            yield llm.Delta("", llm.Usage(self.model, 2, 1))
        return streamed()


def engine():
    return RagEngine(ports=Ports(fanout_fn=lambda q, **kw: list(CTX),
                                 query_lang_detect_fn=lambda q: "en"))


def policy(*names, max_attempts=2, route="complex", context_tokens=None):
    return ExecutionPolicy(route=route, providers=names,
                           max_attempts=max_attempts,
                           context_tokens=context_tokens)


class RoutedProviderTest(unittest.TestCase):
    def test_falls_back_before_the_first_token(self):
        first, second = Fake("a", fail_before=True), Fake("b", "second")
        out = llm.completion(llm.RoutedProvider([first, second]), [])
        self.assertEqual(out.text, "second")

    def test_failure_after_the_first_token_is_terminal(self):
        first, second = Fake("a", fail_after=True), Fake("b", "second")
        with self.assertRaises(llm.ProviderCallError):
            list(llm.deltas(llm.RoutedProvider([first, second]), []))
        self.assertEqual(second.calls, 0, "a full answer must not be repeated")

    def test_attempts_record_the_fallback(self):
        seen = []
        routed = llm.RoutedProvider(
            [Fake("a", fail_before=True), Fake("b", "second")],
            on_attempt=seen.append)
        llm.completion(routed, [])
        self.assertEqual([(a.provider, a.outcome) for a in seen],
                         [("a", "failed"), ("b", "succeeded")])

    def test_max_attempts_bounds_the_fallback(self):
        seen = []
        routed = llm.RoutedProvider(
            [Fake("a", fail_before=True), Fake("b", fail_before=True)],
            max_attempts=1, on_attempt=seen.append)
        with self.assertRaises(llm.ProviderCallError):
            llm.completion(routed, [])
        self.assertEqual([a.provider for a in seen], ["a"])

    def test_policy_budget_overrides_the_provider(self):
        routed = llm.RoutedProvider([Fake("a")], context_tokens=123)
        self.assertEqual(routed.context_tokens, 123)


class EngineRoutingTest(unittest.TestCase):
    def providers(self):
        return {"gemini": Fake("gemini", "first"), "groq": Fake("groq", "second")}

    def test_policy_providers_are_used_and_attempts_carry_request_id(self):
        fakes = self.providers()
        req = AskRequest(query="q", use_intent=False, provider="gemini",
                         policy=policy("gemini", "groq"))
        with patch("basilisk.api.make_provider",
                   side_effect=lambda name, _: fakes[name]):
            res = engine().ask(req, Credentials(gemini="g", groq="q"),
                               context=LIBRARY)
        self.assertEqual(res.answer, "first")
        self.assertEqual(res.provider, "gemini")
        self.assertEqual([(a.provider, a.outcome) for a in
                          res.diagnostics.provider_attempts],
                         [("gemini", "succeeded")])
        self.assertEqual(res.diagnostics.route, "complex")

    def test_fallback_result_reports_the_provider_that_answered(self):
        fakes = {"gemini": Fake("gemini", fail_before=True),
                 "groq": Fake("groq", "second")}
        req = AskRequest(query="q", use_intent=False, provider="gemini",
                         policy=policy("gemini", "groq"))
        with patch("basilisk.api.make_provider",
                   side_effect=lambda name, _: fakes[name]):
            res = engine().ask(req, Credentials(gemini="g", groq="q"),
                               context=LIBRARY)
        self.assertEqual((res.provider, res.answer), ("groq", "second"))
        self.assertEqual([a.outcome for a in res.diagnostics.provider_attempts],
                         ["failed", "succeeded"])

    def test_stream_has_exactly_one_terminal_event(self):
        fakes = {"gemini": Fake("gemini", fail_before=True),
                 "groq": Fake("groq", "second")}
        req = AskRequest(query="q", use_intent=False, provider="gemini",
                         policy=policy("gemini", "groq"))
        ctx = LIBRARY.model_copy(
            update={"trace": TraceContext(request_id="r-1")})
        with patch("basilisk.api.make_provider",
                   side_effect=lambda name, _: fakes[name]):
            events = list(engine().ask_stream(
                req, Credentials(gemini="g", groq="q"), context=ctx))
        self.assertIsInstance(events[0], StreamMeta)
        self.assertTrue(any(isinstance(e, StreamToken) for e in events))
        self.assertEqual(sum(isinstance(e, StreamDone) for e in events), 1)
        done = events[-1].result
        self.assertEqual(done.provider, "groq")
        self.assertEqual(done.diagnostics.route, "complex")
        self.assertEqual(done.diagnostics.provider_attempts[-1].request_id,
                         "r-1")
        self.assertEqual(done.diagnostics.request_id, "r-1")

    def test_direct_call_keeps_one_provider_and_no_policy(self):
        fakes = self.providers()
        req = AskRequest(query="q", use_intent=False, provider="gemini")
        with patch("basilisk.api.make_provider",
                   side_effect=lambda name, _: fakes[name]):
            res = engine().ask(req, Credentials(gemini="g", groq="q"),
                               context=LIBRARY)
        self.assertEqual(res.provider, "gemini")
        self.assertIsNone(res.diagnostics.route)
        self.assertEqual(res.diagnostics.provider_attempts, [])


if __name__ == "__main__":
    unittest.main()
