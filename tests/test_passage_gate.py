"""Optional adapter failures preserve raw evidence; verification is explicit."""

import dataclasses
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from basilisk import cancel, decide, passage_gate, pipeline
from basilisk.api import (
    AskRequest,
    Credentials,
    ExecutionContext,
    GateCapabilities,
    GatePolicy,
    GateResult,
    JevPassageGate,
    LocalThresholdGate,
    NoOpPassageGate,
    Ports,
    RagEngine,
    SearchRequest,
)
from basilisk.corpora import current_workspace, workspace_scope
from basilisk.domain import GroundingPolicy, register, unregister
from basilisk.llm import LLMProvider
from tests.toy_domain import TOY


def hits():
    return [{"id": f"h{i}", "text": f"manual rule {i}", "score": score,
             "metadata": {"sourcebook": "manual", "page": i + 1}}
            for i, score in enumerate((0.2, 0.8))]


class Counting(LLMProvider):
    model = "fixture"

    def __init__(self):
        self.calls = 0

    def complete(self, system, prompt):
        self.calls += 1
        return "manual rule 1. Sources: [manual, p.2]"

    def stream(self, system, prompt):
        yield self.complete(system, prompt)


class PortTest(unittest.TestCase):
    def setUp(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)

    def engine(self, port, **kw):
        return RagEngine(ports=Ports(fanout_fn=lambda *a, **kw: hits(),
            query_lang_detect_fn=lambda q: "en", passage_gate=port, **kw))

    def search(self, port, **kw):
        return self.engine(port, **kw).search(SearchRequest(query="RAW question", domain=TOY.id,
            use_intent=False, use_gate=True), context=ExecutionContext.local())

    def test_noop_is_off_and_local_threshold_is_not_verification(self):
        no_op = self.search(NoOpPassageGate())
        self.assertEqual((len(no_op.hits), no_op.gate_status), (2, "off"))
        queries = []
        port = LocalThresholdGate(lambda q, h: queries.append(q) or h["score"], 0.5)
        local = self.search(port)
        self.assertEqual(([h.id for h in local.hits], local.gate_status), (["h1"], "degraded"))
        self.assertEqual(queries, ["RAW question", "RAW question"])

    def test_strict_enabled_gate_refuses_noop_or_relevance_only(self):
        unregister(TOY.id)
        register(dataclasses.replace(TOY, grounding=GroundingPolicy.STRICT))
        for port in (NoOpPassageGate(), LocalThresholdGate(lambda q, h: 1.0, 0.5)):
            with self.subTest(port=type(port).__name__):
                result = self.search(port)
                self.assertEqual((result.hits, result.gate_status), ([], "off"))

    def test_service_required_verification_cannot_be_disabled_by_request(self):
        engine = self.engine(NoOpPassageGate(), gate_policy=GatePolicy(require_verification=True))
        for enabled in (False, True):
            provider = Counting()
            req = AskRequest(query="RAW question", domain=TOY.id, use_intent=False,
                             use_gate=enabled)
            answer = engine.ask(req, Credentials(), provider=provider,
                                context=ExecutionContext.local())
            stream = list(engine.ask_stream(req, Credentials(), provider,
                                            context=ExecutionContext.local()))
            self.assertEqual((answer.abstained, answer.gate_status, provider.calls),
                             (True, "off", 0))
            self.assertTrue(stream[-1].result.abstained)

    def test_wrapped_jev_preserves_records_and_routes(self):
        records = [{"hit": h, "route": "include" if i else "error", "answers": None}
                   for i, h in enumerate(hits())]
        port = JevPassageGate(gate_fn=lambda q, hs: records)
        result = pipeline.run_gate("raw", hits(), use_gate=True, passage_gate=port)
        self.assertEqual((result.status, result.gated, [h["id"] for h in result.hits]),
                         ("degraded", records, ["h1"]))

    def test_wrapped_jev_and_ports_repr_hide_the_key(self):
        port = JevPassageGate(api_key="private-fixture-key")
        self.assertNotIn("private-fixture-key", repr(port))
        self.assertNotIn("private-fixture-key", repr(Ports(passage_gate=port)))

    def test_required_verification_also_blocks_loose_domain_generation(self):
        engine = self.engine(NoOpPassageGate(), gate_policy=GatePolicy(require_verification=True))
        provider = Counting()
        req = AskRequest(query="RAW question", domain="dnd-5e", use_intent=False)
        answer = engine.ask(req, Credentials(), provider=provider, context=ExecutionContext.local())
        stream = list(engine.ask_stream(req, Credentials(), provider,
                                        context=ExecutionContext.local()))
        self.assertTrue(answer.abstained and stream[-1].result.abstained)
        self.assertEqual(provider.calls, 0)

    def test_production_jev_receives_original_key_sink_and_bounded_token(self):
        sink = object()
        def record(query, hs, **kw):
            self.assertLessEqual(cancel.current().remaining(), 0.1)
            return []

        with mock.patch("basilisk.decide.gate", side_effect=record) as judge:
            port = JevPassageGate(api_key="fake-key", sink=sink)
            self.assertEqual(port.judge("raw", [], timeout_s=0.1).status, "ok")
        judge.assert_called_once_with("raw", [], api_key="fake-key", sink=sink)

    def test_failure_falls_back_standard_and_refuses_strict_without_secret_logs(self):
        def down(q, hs):
            raise RuntimeError("private-fixture-key")

        port = JevPassageGate(gate_fn=down)
        with self.assertLogs(pipeline.log, "WARNING") as logs:
            result = self.search(port)
        self.assertEqual((len(result.hits), result.gate_status), (2, "failed"))
        self.assertNotIn("private-fixture-key", " ".join(logs.output))
        unregister(TOY.id)
        register(dataclasses.replace(TOY, grounding=GroundingPolicy.STRICT))
        self.assertEqual(self.search(port).hits, [])

    def test_timeout_discards_mutation_and_keeps_background_capacity_reserved(self):
        entered, release, done = threading.Event(), threading.Event(), threading.Event()

        class Slow:
            capabilities = GateCapabilities("slow", True)

            def judge(self, query, hs, *, timeout_s):
                entered.set()
                try:
                    release.wait(2)
                    hs[0]["text"] = "late forged answer"
                    return GateResult(hs, None, "ok")
                finally:
                    done.set()

        original = hits()
        started = time.monotonic()
        try:
            result = pipeline.run_gate("raw", original, use_gate=True, passage_gate=Slow(),
                                       policy=GatePolicy(timeout_s=0.03))
            self.assertTrue(entered.is_set())
            self.assertLess(time.monotonic() - started, 1)
            self.assertEqual((result.hits, result.status), (original, "failed"))
            self.assertFalse(done.is_set())
        finally:
            release.set()
            self.assertTrue(done.wait(2))
        self.assertNotIn("forged", original[0]["text"])

    def test_no_queue_when_process_capacity_is_exhausted(self):
        acquired = 0
        try:
            for _ in range(4):
                self.assertTrue(passage_gate._SLOTS.acquire(timeout=1))
                acquired += 1
            result = self.search(JevPassageGate(gate_fn=mock.Mock(side_effect=AssertionError)))
            self.assertEqual((len(result.hits), result.gate_status), (2, "failed"))
        finally:
            for _ in range(acquired):
                passage_gate._SLOTS.release()

    def test_real_jev_partial_deadline_keeps_judged_passages_only(self):
        release, done = threading.Event(), threading.Event()

        def one(client, questions, query, hit, model, sink):
            if hit["id"] == "h1":
                try:
                    release.wait(2)
                finally:
                    done.set()
            return {"hit": hit, "route": "include"}

        try:
            with mock.patch.object(decide, "_shared_client", return_value=object()), \
                    mock.patch.object(decide, "gate_questions", return_value={}), \
                    mock.patch.object(decide, "_gate_one", side_effect=one):
                result = pipeline.run_gate("raw", hits(), use_gate=True, jev_api_key="fake",
                                           policy=GatePolicy(timeout_s=0.1))
            self.assertEqual((result.status, [h["id"] for h in result.hits]),
                             ("degraded", ["h0"]))
            self.assertEqual([r["route"] for r in result.gated], ["include", "error"])
        finally:
            release.set()
            self.assertTrue(done.wait(2))

    def test_real_jev_background_futures_retain_capacity_after_adapter_returns(self):
        release = threading.Event()
        condition = threading.Condition()
        active = peak = 0

        def one(client, questions, query, hit, model, sink):
            nonlocal active, peak
            with condition:
                active += 1
                peak = max(peak, active)
            try:
                release.wait(3)
                return {"hit": hit, "route": "include"}
            finally:
                with condition:
                    active -= 1
                    condition.notify_all()

        try:
            with mock.patch.object(decide, "_shared_client", return_value=object()), \
                    mock.patch.object(decide, "gate_questions", return_value={}), \
                    mock.patch.object(decide, "_gate_one", side_effect=one):
                for _ in range(6):
                    result = pipeline.run_gate("raw", hits() * 2, use_gate=True,
                        jev_api_key="fake", policy=GatePolicy(timeout_s=0.04))
                    self.assertEqual(result.status, "failed")
            self.assertEqual(peak, 16)  # four retained groups × four inner workers
            self.assertEqual(active, 16)
        finally:
            release.set()
            with condition:
                self.assertTrue(condition.wait_for(lambda: active == 0, timeout=3))

    def test_worker_preserves_context_and_parent_cancellation_propagates(self):
        token = cancel.CancelToken()

        def judge(query, hs):
            self.assertEqual(current_workspace(), "tenant-a")
            token.cancel()
            return [{"route": "include", "hit": h} for h in hs]

        with cancel.scope(token), workspace_scope("tenant-a"):
            with self.assertRaises(cancel.OperationCancelled):
                pipeline.run_gate("raw", hits(), use_gate=True, gate_fn=judge)

    def test_partial_submit_failure_tracks_running_children_and_closes_pool(self):
        release = threading.Event()
        condition = threading.Condition()
        active = peak = 0
        closed = []

        class PartialPool:
            def __init__(self, max_workers):
                self.pool = ThreadPoolExecutor(max_workers=max_workers)
                self.submitted = 0

            def submit(self, *args):
                self.submitted += 1
                if self.submitted == 5:
                    raise RuntimeError("synthetic submit failure")
                return self.pool.submit(*args)

            def shutdown(self, **kw):
                closed.append(True)
                return self.pool.shutdown(**kw)

        def one(client, questions, query, hit, model, sink):
            nonlocal active, peak
            with condition:
                active += 1
                peak = max(peak, active)
            try:
                release.wait(3)
                return {"hit": hit, "route": "include"}
            finally:
                with condition:
                    active -= 1
                    condition.notify_all()

        try:
            with mock.patch.object(decide, "_shared_client", return_value=object()), \
                    mock.patch.object(decide, "gate_questions", return_value={}), \
                    mock.patch.object(decide, "_gate_one", side_effect=one), \
                    mock.patch.object(decide, "ThreadPoolExecutor", PartialPool):
                for _ in range(6):
                    result = pipeline.run_gate("raw", hits() * 3, use_gate=True, jev_api_key="fake")
                    self.assertEqual(result.status, "failed")
            self.assertEqual((peak, active, len(closed)), (16, 16, 4))
        finally:
            release.set()
            with condition:
                self.assertTrue(condition.wait_for(lambda: active == 0, timeout=3))

    def test_invalid_local_scores_are_unjudged_and_invalid_policy_is_rejected(self):
        for value in (float("nan"), float("inf"), True, "bad"):
            port = LocalThresholdGate(lambda q, h, v=value: v, 0.5)
            self.assertEqual(self.search(port).gate_status, "failed")
        for timeout in (0, -1, float("nan"), float("inf"), 121, True):
            with self.assertRaises(ValueError):
                GatePolicy(timeout_s=timeout)

    def test_untyped_result_falls_back_and_unverified_ok_is_degraded(self):
        class Adapter:
            capabilities = GateCapabilities("unverified")

            def judge(self, query, hs, *, timeout_s):
                return {"hits": hs, "status": "ok"}

        self.assertEqual(self.search(Adapter()).gate_status, "failed")
        with mock.patch.object(Adapter, "judge", lambda self, q, hs, **kw:
                               GateResult(hs, None, "ok")):
            self.assertEqual(self.search(Adapter()).gate_status, "degraded")

    def test_explicit_adapter_cannot_inject_evidence_into_shared_pipeline(self):
        class Adapter:
            capabilities = GateCapabilities("forged", True)

            def judge(self, query, hs, *, timeout_s):
                hs[0]["text"] = "forged with same id and matching scope"
                return GateResult([hs[0]], None, "ok")

        self.assertEqual(self.search(Adapter()).hits, [])
