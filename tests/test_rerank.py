"""Bounded opt-in ranking, fail-safe order and real worker termination."""

import dataclasses
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import psutil

from basilisk import cancel, diagnostics, pipeline, rerank
from basilisk.api import (
    AccessRevokedError,
    CrossEncoderReranker,
    EvidenceFilter,
    ExecutionContext,
    Ports,
    RagEngine,
    RerankPolicy,
    RerankScores,
    SearchRequest,
)


def hits():
    return [{"id": f"h{i}", "text": f"source passage {i}", "score": 1 / (i + 1),
             "metadata": {"sourcebook": "book", "page": i + 1}} for i in range(4)]


class Provider:
    def __init__(self, scores=(0.1, 0.9)):
        self.scores = scores
        self.requests = []

    def rerank(self, request):
        self.requests.append(request)
        return RerankScores(self.scores, "fixture", 64, 1024)


class RerankTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(rerank._SLOT.acquire(timeout=2))
        rerank._SLOT.release()

    def test_only_prefix_is_reordered_with_stable_scores_and_original_metadata(self):
        original = hits()
        provider = Provider()
        result = rerank.rerank("raw question", original, provider, RerankPolicy(max_candidates=2))
        self.assertEqual([h["id"] for h in result], ["h1", "h0", "h2", "h3"])
        self.assertIs(result[0], original[1])
        self.assertEqual(result[0]["score"], 0.5)  # no invented cross-encoder score semantics
        self.assertEqual(provider.requests[0].query, "raw question")
        self.assertEqual(provider.requests[0].passages, ("source passage 0", "source passage 1"))
        self.assertFalse(hasattr(provider.requests[0], "sources"))

    def test_n_and_token_budget_bound_request_and_ties_keep_rrf_order(self):
        provider = Provider((0.5, 0.5))
        original = hits()
        result = rerank.rerank("q" * 9000, original, provider,
            RerankPolicy(max_candidates=4, max_pair_tokens=64, max_total_tokens=128))
        self.assertEqual(result, original)
        self.assertEqual(len(provider.requests[0].passages), 2)
        self.assertEqual(len(provider.requests[0].query), 2048)
        self.assertEqual(rerank.rerank("q", [], provider, RerankPolicy()), [])
        self.assertEqual(len(provider.requests), 1)

    def test_invalid_scores_memory_tokens_or_failure_preserve_order_and_mark_degraded(self):
        valid = RerankScores((0.1, 0.9), "fixture", 64, 1024)
        for change in ({"scores": ()}, {"scores": (float("nan"), 0.9)},
                       {"scores": (True, 0.9)}, {"input_tokens": 100000},
                       {"peak_memory_bytes": 5 * 1024**3}, {"cost_usd": float("inf")}):
            value = dataclasses.replace(valid, **change)
            provider = mock.Mock(rerank=mock.Mock(return_value=value))
            trace = diagnostics.Trace()
            original = hits()
            with diagnostics.tracing(trace):
                result = rerank.rerank("raw", original, provider, RerankPolicy(max_candidates=2))
            self.assertIs(result, original)
            self.assertEqual(trace.degraded, ["rerank"])
        provider = mock.Mock(rerank=mock.Mock(side_effect=RuntimeError("fixture-private-key")))
        with self.assertLogs(rerank.log, "WARNING") as logs:
            rerank.rerank("q", hits(), provider, RerankPolicy())
        self.assertNotIn("fixture-private-key", " ".join(logs.output))

    def test_timeout_retains_capacity_and_discards_late_output(self):
        release, done = threading.Event(), threading.Event()

        class Slow(Provider):
            def rerank(self, request):
                try:
                    release.wait(2)
                    return super().rerank(request)
                finally:
                    done.set()

        original = hits()
        try:
            self.assertIs(rerank.rerank("q", original, Slow(), RerankPolicy(timeout_s=0.03)),
                          original)
            provider = Provider()
            self.assertIs(rerank.rerank("q", original, provider, RerankPolicy()), original)
            self.assertEqual(provider.requests, [])
        finally:
            release.set()
            self.assertTrue(done.wait(2))

    def test_parent_cancellation_propagates_instead_of_degrading(self):
        token = cancel.CancelToken()

        class Cancelling(Provider):
            def rerank(self, request):
                token.cancel()
                return super().rerank(request)

        with cancel.scope(token), self.assertRaises(cancel.OperationCancelled):
            rerank.rerank("q", hits(), Cancelling(), RerankPolicy())

    def test_pipeline_filters_before_rerank_and_gives_gate_raw_query_and_canonical_hits(self):
        original = hits()
        for hit in original:
            hit["metadata"].update(workspace="owner", notebook="rules", visibility="public")
        original[2]["metadata"]["workspace"] = "foreign"
        original[3]["metadata"]["visibility"] = "dm"
        provider, seen = Provider(), []
        result = pipeline.retrieve("raw negative: not allowed", pipeline.QueryOptions(
            use_intent=False, use_gate=True, notebook="rules", workspace="owner",
            fanout_fn=lambda *a, **kw: original, query_lang_detect_fn=lambda q: None,
            evidence_filters=(EvidenceFilter(visibility=("public",)),), rerank_provider=provider,
            gate_fn=lambda q, hs: seen.append((q, [h["id"] for h in hs])) or [
                {"hit": h, "route": "include"} for h in hs]))
        self.assertEqual(provider.requests[0].passages, ("source passage 0", "source passage 1"))
        self.assertEqual(seen, [("raw negative: not allowed", ["h1", "h0"])])
        self.assertEqual([h["id"] for h in result.hits], ["h1", "h0"])

    def test_invalid_policy_limits_are_rejected(self):
        for kw in ({"max_candidates": 0}, {"max_candidates": 1000}, {"max_pair_tokens": 513},
                   {"max_pair_tokens": True}, {"max_total_tokens": 1}, {"timeout_s": 0},
                   {"timeout_s": float("nan")}, {"max_model_memory_bytes": 1}):
            with self.assertRaises(ValueError):
                RerankPolicy(**kw)

    def test_live_permission_loss_before_or_during_rerank_stops_dispatch_or_gate(self):
        def run_case(revoke_during_provider):
            allowed, seen = True, []

            def search(*args, **kw):
                nonlocal allowed
                if not revoke_during_provider:
                    allowed = False
                return hits()[:2]

            class Changing(Provider):
                def rerank(self, request):
                    nonlocal allowed
                    allowed = False
                    return super().rerank(request)

            provider = Changing()
            engine = RagEngine(ports=Ports(fanout_fn=search, rerank_provider=provider,
                access_authorizer=lambda r, c: allowed, query_lang_detect_fn=lambda q: None,
                gate_fn=lambda q, hs: seen.append(hs) or []))
            with self.assertRaises(AccessRevokedError):
                engine.search(SearchRequest(query="q", use_intent=False, use_gate=True),
                              context=ExecutionContext.local())
            self.assertEqual(len(provider.requests), int(revoke_during_provider))
            self.assertEqual(seen, [])

        for during in (False, True):
            with self.subTest(during=during):
                run_case(during)


class WorkerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.provider = CrossEncoderReranker(Path(tmp.name), "fixture@revision")
        self.request = rerank.RerankRequest("private source question", ("one", "two"),
                                           RerankPolicy(timeout_s=3))

    def run_script(self, script, request=None):
        with mock.patch.object(CrossEncoderReranker, "_command", return_value=[
                sys.executable, "-c", script]):
            return self.provider.rerank(request or self.request)

    def test_real_worker_ipc_does_not_inherit_provider_credentials(self):
        script = ("import json,os,sys; assert 'GROQ_API_KEY' not in os.environ; "
                  "request=json.load(sys.stdin); assert len(request['passages'])==2; "
                  "print(json.dumps(dict(scores=[0.1,0.9],input_tokens=4,peak_memory_bytes=1)))")
        with mock.patch.dict("os.environ", {"GROQ_API_KEY": "fixture-private-key"}):
            result = self.run_script(script)
        self.assertEqual((result.scores, result.input_tokens), ((0.1, 0.9), 4))

    def test_owned_worker_is_killed_and_reaped_on_timeout_or_memory_excess(self):
        actual = subprocess.Popen
        created = []

        def record(*args, **kw):
            proc = actual(*args, **kw)
            created.append(proc)
            return proc

        for script, policy, error in (
            ("import time;time.sleep(3)", RerankPolicy(timeout_s=0.1), TimeoutError),
            ("import time;x=bytearray(64*1024*1024);time.sleep(3)",
             RerankPolicy(max_model_memory_bytes=16*1024**2), MemoryError),
        ):
            with mock.patch.object(rerank.subprocess, "Popen", side_effect=record):
                with self.assertRaises(error):
                    self.run_script(script, dataclasses.replace(self.request, policy=policy))
            self.assertIsNotNone(created[-1].poll())
            self.assertLess(created[-1].returncode, 0)

    def test_output_size_and_reported_peak_memory_are_bounded(self):
        with self.assertRaises(ValueError):
            self.run_script("print('x'*70000)")
        oversized = json.dumps(dict(scores=[1, 2], input_tokens=4, peak_memory_bytes=5*1024**3))
        with self.assertRaises(MemoryError):
            self.run_script("print(" + repr(oversized) + ")")

    def test_unicode_passages_use_utf8_without_ascii_escape_budget_inflation(self):
        request = dataclasses.replace(self.request, passages=tuple("я" * 4096 for _ in range(16)))
        script = ("import json,sys; r=json.load(sys.stdin); n=len(r['passages']); "
                  "print(json.dumps(dict(scores=[1.0]*n,input_tokens=n,peak_memory_bytes=1)))")
        result = self.run_script(script, request)
        self.assertEqual(len(result.scores), 16)

    def test_descendant_is_stopped_even_when_worker_leader_exits_successfully(self):
        pid_path = self.provider.model_path / "descendant.pid"
        script = (
            "import json,subprocess,sys;from pathlib import Path;"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)']);"
            f"Path({str(pid_path)!r}).write_text(str(p.pid));"
            "print(json.dumps(dict(scores=[0.1,0.9],input_tokens=4,peak_memory_bytes=1)))"
        )
        self.run_script(script)
        pid = int(pid_path.read_text())
        until = time.monotonic() + 2
        while time.monotonic() < until:
            try:
                child = psutil.Process(pid)
                if child.status() == psutil.STATUS_ZOMBIE:
                    return  # terminated; its adoptive parent reaps the non-child
            except psutil.NoSuchProcess:
                return
            time.sleep(0.01)
        child.kill()  # owned test descendant cleanup even on regression
        self.fail("worker descendant survived process-group cleanup")
