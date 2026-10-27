"""Cancellation and deadlines (TZ C10.3).

A disconnected client used to leave the worker translating, judging and
generating for nobody. A CancelToken (cancel() from any thread, or a
deadline) stops the request between stages and after every generated
chunk: the worker is free within one step. Fakes only.
"""

import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import cancel, decide, llm, pipeline, retrieve
from basilisk.api import (
    AskRequest,
    CancelledError,
    CancelToken,
    DeadlineExceededError,
    ExecutionContext,
    Ports,
    RagEngine,
    SearchRequest,
    StreamMeta,
)
from basilisk.cancel import OperationCancelled
from basilisk.credentials import Credentials

LIBRARY = ExecutionContext.local()

CTX = [{"id": "srd51-p74-0", "text": "Grappling uses Athletics.", "score": 0.9,
        "metadata": {"sourcebook": "srd51", "page": 74}}]


class Endless(llm.LLMProvider):
    """Streams a chunk every `every` seconds, up to `n` chunks."""

    model = "endless"

    def __init__(self, every=0.1, n=200):
        self.every, self.n = every, n
        self.closed = self.completed = False

    def complete(self, system_prompt, user_prompt):
        self.completed = True
        return "whole"

    def stream(self, system_prompt, user_prompt):
        try:
            for i in range(self.n):
                time.sleep(self.every)
                yield f"t{i} "
        finally:
            self.closed = True


def engine(searched=None, **ports):
    def fanout(q, **kw):
        if searched is not None:
            searched.append(q)
        return list(CTX)

    return RagEngine(ports=Ports(fanout_fn=fanout,
                                 query_lang_detect_fn=lambda q: "en", **ports))


REQ = AskRequest(query="How does grappling work?", use_intent=False)


class StreamCancelTest(unittest.TestCase):
    def test_cancel_frees_the_worker_within_a_second(self):
        token, provider, outcome = CancelToken(), Endless(), {}

        def worker():
            try:
                for _ in engine().ask_stream(REQ, Credentials(), provider=provider,
                                             cancel=token, context=LIBRARY):
                    pass
            except CancelledError as e:
                outcome["error"] = e

        t = threading.Thread(target=worker)
        t.start()
        time.sleep(0.35)
        cancelled_at = time.monotonic()
        token.cancel()
        t.join(timeout=2)
        freed_after = time.monotonic() - cancelled_at
        self.assertFalse(t.is_alive())
        self.assertLessEqual(freed_after, 1.0)
        self.assertEqual(outcome["error"].code, "CANCELLED")
        self.assertTrue(provider.closed)

    def test_deadline_stops_a_slow_generation(self):
        provider = Endless(every=0.1)
        t0 = time.monotonic()
        stream = engine().ask_stream(REQ, Credentials(), provider=provider,
                                     cancel=CancelToken(deadline_s=0.3), context=LIBRARY)
        with self.assertRaises(DeadlineExceededError) as cm:
            for _ in stream:
                pass
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(cm.exception.code, "DEADLINE_EXCEEDED")
        self.assertTrue(provider.closed)

    def test_uncancelled_stream_is_untouched(self):
        events = list(engine().ask_stream(REQ, Credentials(),
                                          provider=Endless(every=0, n=3),
                                          cancel=CancelToken(), context=LIBRARY))
        self.assertIsInstance(events[0], StreamMeta)
        self.assertEqual(events[-1].result.answer, "t0 t1 t2 ")


class StageCancelTest(unittest.TestCase):
    def test_cancelled_before_retrieval_searches_nothing(self):
        token, searched = CancelToken(), []
        token.cancel()
        with self.assertRaises(CancelledError):
            engine(searched).search(SearchRequest(query="q"), cancel=token, context=LIBRARY)
        self.assertEqual(searched, [])

    def test_ask_stops_before_the_provider(self):
        token, provider = CancelToken(), Endless()
        token.cancel()
        with self.assertRaises(CancelledError):
            engine().ask(REQ, Credentials(), provider=provider, cancel=token, context=LIBRARY)
        self.assertFalse(provider.completed)

    def test_translation_stops_between_targets(self):
        token, calls = CancelToken(), []

        class Tr:
            def translate(self, text, src, tgt):
                calls.append(tgt)
                token.cancel()  # cancelled while the first target runs
                return f"{tgt}:{text}"

        with cancel.scope(token), self.assertRaises(OperationCancelled) as cm:
            retrieve.query_variants("q", "uk", ["en", "ru", "de"], Tr())
        self.assertEqual((calls, cm.exception.stage), (["en"], "translate"))

    def test_gate_is_left_at_once_and_not_reported_as_failed(self):
        token = CancelToken()
        slow = SimpleNamespace(system_one=lambda **kw: time.sleep(1.2))
        hits = [dict(CTX[0], id=f"h{i}") for i in range(3)]
        threading.Timer(0.2, token.cancel).start()
        t0 = time.monotonic()
        with mock.patch.object(decide, "_shared_client", return_value=slow), \
                mock.patch.object(decide, "gate_questions", return_value={}), \
                cancel.scope(token), self.assertRaises(OperationCancelled):
            pipeline.run_gate("q", hits, use_gate=True, jev_api_key="k")
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_no_token_means_no_checks(self):
        cancel.check("anything")  # no current token: a no-op
        self.assertIsNone(cancel.current())


class TokenTest(unittest.TestCase):
    def test_reasons_and_remaining(self):
        token = CancelToken(deadline_s=10)
        self.assertIsNone(token.reason())
        self.assertGreater(token.remaining(), 9)
        token.cancel()
        self.assertEqual(token.reason(), "cancelled")
        self.assertIsNone(CancelToken().remaining())

    def test_bad_deadline_fails_loudly(self):
        with self.assertRaises(ValueError):
            CancelToken(deadline_s=0)


if __name__ == "__main__":
    unittest.main()
