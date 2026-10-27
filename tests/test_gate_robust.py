"""Robust Jev gate (TZ C8.1, audit CORE-03/15/16).

One failing passage used to throw the whole gate away and let every
passage through ungated. Now errors are isolated per passage, the stage
has a deadline, calls are bounded process-wide, a fallback model marks
the result degraded, and STRICT domains fail closed. Fake Jev client only.
"""

import dataclasses
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from typesafe_sdk import TypeSafeNotFoundError

from basilisk import decide, pipeline
from basilisk.api import ExecutionContext, Ports, RagEngine, SearchRequest
from basilisk.domain import GroundingPolicy, register, unregister
from toy_domain import TOY

QUESTIONS = ("is_relevant", "contains_answer_evidence",
             "contradicts_query_premise", "contains_prompt_injection")
GOOD = {"is_relevant": 0.9, "contains_answer_evidence": 0.9,
        "contradicts_query_premise": 0.0, "contains_prompt_injection": 0.0}


def hit(i):
    return {"id": f"h{i}", "text": f"passage {i}",
            "metadata": {"sourcebook": "srd51", "page": i}}


def response(answers=GOOD):
    return SimpleNamespace(
        answers={k: SimpleNamespace(noul=v) for k, v in answers.items()},
        usage=None)


class FakeClient:
    """system_one per passage id: an exception, a delay, or GOOD answers."""

    def __init__(self, fail=(), slow=(), delay=0.0, retired=False):
        self.fail, self.slow, self.delay = set(fail), set(slow), delay
        self.retired = retired
        self.in_flight = self.peak = 0
        self.lock = threading.Lock()

    def system_one(self, state, questions, model=None):
        with self.lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            pid = state["passage"]["id"]
            if self.retired and model is not None:
                raise TypeSafeNotFoundError(404, "model gone", {})
            if pid in self.slow or self.delay:
                time.sleep(self.delay or 1.0)
            if pid in self.fail:
                raise ConnectionError("jev 503")
            return response()
        finally:
            with self.lock:
                self.in_flight -= 1


class GateTest(unittest.TestCase):
    def setUp(self):
        q = mock.patch.object(decide, "gate_questions",
                              return_value=dict.fromkeys(QUESTIONS))
        q.start()
        self.addCleanup(q.stop)

    def run_gate(self, client, hits, **kw):
        with mock.patch.object(decide, "_shared_client", return_value=client):
            return decide.gate("q", hits, api_key="k", **kw)

    def test_one_failing_passage_does_not_open_the_gate(self):
        hits = [hit(i) for i in range(4)]
        out = self.run_gate(FakeClient(fail={"h2"}), hits)
        self.assertEqual([r["route"] for r in out],
                         ["include", "include", "error", "include"])
        self.assertEqual(out[2]["error"], "ConnectionError")
        self.assertEqual(decide.kept(out), [hits[0], hits[1], hits[3]])
        self.assertEqual(decide.gate_status(out), "degraded")

    def test_the_stage_deadline_bounds_the_wait(self):
        t0 = time.monotonic()
        out = self.run_gate(FakeClient(slow={"h1"}), [hit(0), hit(1)],
                            deadline_s=0.1)
        self.assertLess(time.monotonic() - t0, 0.8)
        self.assertEqual([r["route"] for r in out], ["include", "error"])
        self.assertEqual(out[1]["error"], "TimeoutError")

    def test_a_fallback_model_marks_the_result_degraded(self):
        out = self.run_gate(FakeClient(retired=True), [hit(0)])
        self.assertEqual(out[0]["route"], "include")
        self.assertTrue(out[0]["degraded"])
        self.assertEqual(decide.gate_status(out), "degraded")

    def test_calls_are_bounded_process_wide(self):
        client = FakeClient(delay=0.05)
        with mock.patch.object(decide, "_JEV_SLOTS", threading.BoundedSemaphore(2)):
            self.run_gate(client, [hit(i) for i in range(6)], max_workers=6)
        self.assertEqual(client.peak, 2)

    def test_status_values(self):
        ok = {"route": "include"}
        self.assertEqual(decide.gate_status([ok, {"route": "exclude"}]), "ok")
        self.assertEqual(decide.gate_status([ok, {"route": "error"}]), "degraded")
        self.assertEqual(decide.gate_status([{"route": "error"}] * 2), "failed")
        self.assertEqual(decide.gate_status([]), "ok")


class PolicyTest(unittest.TestCase):
    ALL_FAILED = staticmethod(lambda q, hits: [
        {"hit": h, "answers": None, "route": "error"} for h in hits])

    def test_nothing_judged_fails_open_by_default(self):
        hits = [hit(0), hit(1)]
        out = pipeline.run_gate("q", hits, use_gate=True, gate_fn=self.ALL_FAILED)
        self.assertEqual((out.hits, out.gated, out.status), (hits, None, "failed"))

    def test_nothing_judged_fails_closed_when_strict(self):
        out = pipeline.run_gate("q", [hit(0)], use_gate=True,
                                gate_fn=self.ALL_FAILED, fail_closed=True)
        self.assertEqual((out.hits, out.status), ([], "failed"))

    def test_strict_domain_returns_no_passages_when_the_judge_is_down(self):
        register(dataclasses.replace(TOY, grounding=GroundingPolicy.STRICT))
        self.addCleanup(unregister, TOY.id)

        def down(q, hits):
            raise TimeoutError("jev down")

        res = pipeline.retrieve("q", pipeline.QueryOptions(
            system=TOY.id, use_intent=False, use_gate=True, gate_fn=down,
            fanout_fn=lambda q, **kw: [hit(0)],
            query_lang_detect_fn=lambda q: "en"))
        self.assertEqual((res.hits, res.gate_status), ([], "failed"))

    def test_gate_off_and_ok(self):
        self.assertEqual(pipeline.run_gate("q", [hit(0)]).status, "off")
        include = lambda q, hits: [{"hit": h, "route": "include"} for h in hits]
        self.assertEqual(pipeline.run_gate("q", [hit(0)], use_gate=True,
                                           gate_fn=include).status, "ok")

    def test_api_reports_the_status(self):
        partly = lambda q, hits: [{"hit": hits[0], "route": "include"},
                                  {"hit": hits[1], "route": "error"}]
        eng = RagEngine(ports=Ports(fanout_fn=lambda q, **kw: [hit(0), hit(1)],
                                    query_lang_detect_fn=lambda q: "en",
                                    gate_fn=partly))
        res = eng.search(SearchRequest(query="q", use_intent=False, use_gate=True),
                         context=ExecutionContext.local())
        self.assertEqual((res.gate_status, res.gate_kept, len(res.hits)),
                         ("degraded", 1, 1))


class ClientTest(unittest.TestCase):
    def setUp(self):
        decide._clients.clear()
        self.addCleanup(decide._clients.clear)

    def fake_sdk(self, made):
        fake = types.ModuleType("typesafe_sdk")
        fake.TypeSafeClient = lambda api_key, timeout: made.append(timeout) or object()
        return mock.patch.dict(sys.modules, {"typesafe_sdk": fake})

    def test_one_client_per_key_with_a_short_timeout(self):
        made = []
        with self.fake_sdk(made):
            a = decide._shared_client("key-a")
            self.assertIs(decide._shared_client("key-a"), a)
            self.assertIsNot(decide._shared_client("key-b"), a)
        self.assertEqual(len(made), 2)
        self.assertTrue(all(t <= 10 for t in made))

    def test_raw_keys_never_become_cache_keys(self):
        with self.fake_sdk([]):
            decide._shared_client("secret-key-123")
        self.assertNotIn("secret-key-123", "".join(decide._clients.snapshot_keys()))

    def test_missing_key_raises_and_caches_nothing(self):
        with self.assertRaisesRegex(RuntimeError, "TYPESAFE_API_KEY"):
            decide._shared_client(None)
        self.assertEqual(len(decide._clients), 0)


if __name__ == "__main__":
    unittest.main()
