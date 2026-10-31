"""Finite related-query execution and same-state retries share one budget."""

import dataclasses
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from basilisk import decide, decompose, index, retrieve, settings, store
from basilisk.api import (
    AccessRevokedError,
    AuthorizedCorpus,
    CancelledError,
    CancelToken,
    Credentials,
    DeadlineExceededError,
    DecompositionBusyError,
    DecompositionError,
    DecompositionPolicy,
    DecompositionStaleError,
    EvidenceFilter,
    ExecutionBudget,
    ExecutionContext,
    GatePolicy,
    GateResult,
    IngestRequest,
    Ports,
    RagEngine,
    RerankPolicy,
    RulesetRef,
    ScopeError,
    SearchRequest,
    SourceMetadata,
    SubqueryPlan,
)
from tests.test_documents_api import RULE, fake_encode, pdf_bytes

CTX = ExecutionContext(workspace="owner", corpus=AuthorizedCorpus.of_notebook("rules"))
REF = RulesetRef(system="dnd-5e", edition="2014")
QUERIES = ("grapple speed", "escape action", "grapple action cost")


class Planner:
    def __init__(self, queries=QUERIES):
        self.queries, self.calls = queries, []

    def plan(self, request):
        self.calls.append(request)
        return SubqueryPlan(queries=self.queries, tokens_used=20)


class DecompositionTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(decompose._SLOT.acquire(timeout=2))
        decompose._SLOT.release()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        override = settings.override(settings.Settings(data_dir=Path(tmp.name) / "data"))
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)
        for name, value in (("load_encoder", lambda name=None: (fake_encode, fake_encode)),
                            ("detect_book_language", lambda *a, **kw: "en"),
                            ("ensure_translation_packs", lambda *a, **kw: {})):
            patch = mock.patch.object(index, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        store.clear_cache()
        self.addCleanup(store.clear_cache)
        retrieve._BM25_CACHE.clear()
        self.addCleanup(retrieve._BM25_CACHE.clear)
        self.planner, self.calls = Planner(), []
        self.policy = EvidenceFilter(visibility=("public",))
        self.allowed = True

        def fanout(query, **kw):
            self.calls.append((query, kw))
            return retrieve.fanout_search(query, **kw)

        self.engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None,
            query_planner=self.planner, fanout_fn=fanout,
            decomposition_policy=DecompositionPolicy(max_total_candidates=12),
            evidence_policy_provider=lambda c: self.policy,
            source_metadata_provider=lambda id, c: SourceMetadata(visibility="public"),
            access_authorizer=lambda r, c: self.allowed))
        self.docs = []
        for edition in ("2014", "2024"):
            self.docs.append(self.engine.ingest(IngestRequest(notebook="rules",
                ruleset=RulesetRef(system="dnd-5e", edition=edition)),
                pdf_bytes([RULE * 5 + edition]), context=CTX))
        self.request = SearchRequest(query="Compare grapple speed and escape action cost",
            notebook="rules", sources=[self.docs[0].doc_id], ruleset=REF,
            use_intent=False, content_only=True, k=10)

    def prepare(self, engine=None, request=None, context=CTX):
        return (engine or self.engine).prepare_decomposition(request or self.request,
                                                            context=context)

    def test_three_steps_share_budget_scope_edition_sources_and_retry_reuses_every_step(self):
        state = self.prepare()
        first = self.engine.search_decomposed(self.request, state=state, context=CTX)
        replay = self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.assertEqual((first.status, first.candidates_reserved, replay.candidates_reserved),
                         ("complete", 12, 12))
        self.assertEqual((len(self.planner.calls), len(self.calls)), (1, 3))
        self.assertEqual(sum(kw["k"] for _, kw in self.calls), 12)
        for step in replay.steps:
            self.assertTrue(step.reused)
            self.assertEqual({h.source for h in step.result.hits}, {self.docs[0].doc_id})
            self.assertTrue(all(h.edition == "2014" for h in step.result.hits))
        for query, kw in self.calls:
            self.assertIn(query, QUERIES)
            self.assertEqual((kw["sourcebooks"], kw["notebook"], kw["content_only"]),
                             ([self.docs[0].doc_id], "rules", True))
            self.assertEqual(kw["ruleset"], REF)
        self.assertEqual((first.planner_tokens_reserved, replay.planner_tokens_used), (1024, 20))

    def test_default_planner_is_one_original_query_and_empty_selection_stays_empty(self):
        engine = RagEngine(ports=dataclasses.replace(self.engine._ports, query_planner=None))
        request = self.request.model_copy(update={"sources": []})
        result = engine.search_decomposed(request, context=CTX)
        self.assertEqual(len(result.steps), 1)
        self.assertEqual((result.steps[0].query, result.steps[0].result.hits), (request.query, []))
        self.assertEqual(result.planner_tokens_reserved, 0)

    def test_caller_budget_caps_total_not_each_subquery_independently(self):
        context = CTX.model_copy(update={"budget": ExecutionBudget(max_k=5)})
        request = self.request.model_copy(update={"k": 5})
        result = self.engine.search_decomposed(request, context=context)
        self.assertEqual((result.candidate_limit, result.candidates_reserved), (5, 5))
        self.assertEqual([kw["k"] for _, kw in self.calls], [2, 2, 1])

    def test_partial_failure_is_terminal_and_retry_does_not_reset_budget(self):
        original = self.engine._ports.fanout_fn

        def fail(query, **kw):
            if query == QUERIES[1]:
                self.calls.append((query, kw))
                raise RuntimeError("private-fixture-key")
            return original(query, **kw)

        engine = RagEngine(ports=dataclasses.replace(self.engine._ports, fanout_fn=fail))
        state = self.prepare(engine)
        first = engine.search_decomposed(self.request, state=state, context=CTX)
        replay = engine.search_decomposed(self.request, state=state, context=CTX)
        self.assertEqual((first.status, first.steps[1].error_code), ("partial", "RETRIEVAL_ERROR"))
        self.assertNotIn("private-fixture-key", replay.model_dump_json())
        self.assertEqual((len(self.calls), replay.candidates_reserved), (3, 12))

    def test_state_is_bound_to_scope_request_and_policy(self):
        state = self.prepare()
        for req, context in ((self.request, CTX.model_copy(update={"workspace": "other"})),
                             (self.request.model_copy(update={"sources": []}), CTX),
                             (self.request.model_copy(update={"ruleset": RulesetRef(
                                 system="dnd-5e", edition="2024")}), CTX)):
            with self.assertRaises(ScopeError):
                self.engine.search_decomposed(req, state=state, context=context)
        engine = RagEngine(ports=dataclasses.replace(self.engine._ports,
            decomposition_policy=DecompositionPolicy(max_total_candidates=20)))
        with self.assertRaises(ScopeError):
            engine.search_decomposed(self.request, state=state, context=CTX)
        self.assertEqual(self.calls, [])

    def test_cached_evidence_is_revalidated_and_source_or_policy_changes_are_stale(self):
        state = self.prepare()
        self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.allowed = False
        with self.assertRaises(AccessRevokedError):
            self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.allowed = True
        self.policy = EvidenceFilter(visibility=())
        with self.assertRaises(DecompositionStaleError):
            self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.policy = EvidenceFilter(visibility=("public",))
        self.engine.revoke_source(self.docs[0].doc_id, context=CTX)
        with self.assertRaises(DecompositionStaleError):
            self.engine.search_decomposed(self.request, state=state, context=CTX)

    def test_replay_cannot_bypass_stricter_verification_in_another_engine(self):
        state = self.prepare()
        initial = self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.assertTrue(all(step.result.hits for step in initial.steps))
        with self.assertRaises(ScopeError):
            RagEngine(ports=self.engine._ports).search_decomposed(
                self.request, state=state, context=CTX)
        strict = RagEngine(ports=dataclasses.replace(self.engine._ports,
            gate_policy=GatePolicy(require_verification=True)))
        with self.assertRaises(ScopeError):
            strict.search_decomposed(self.request, state=state, context=CTX)
        fresh = strict.search_decomposed(self.request, context=CTX)
        self.assertTrue(all(not step.result.hits for step in fresh.steps))

    def test_current_engine_verification_policy_change_invalidates_replay(self):
        state = self.prepare()
        self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.engine._ports = dataclasses.replace(self.engine._ports,
            gate_policy=GatePolicy(require_verification=True))
        with self.assertRaises(ScopeError):
            self.engine.search_decomposed(self.request, state=state, context=CTX)

    def test_domain_grounding_change_invalidates_old_evidence(self):
        from basilisk.domain import GroundingPolicy, get_adapter, register

        original = get_adapter("dnd-5e")
        state = self.prepare()
        self.engine.search_decomposed(self.request, state=state, context=CTX)
        try:
            register(dataclasses.replace(original, grounding=GroundingPolicy.STRICT), replace=True)
            with self.assertRaises(ScopeError):
                self.engine.search_decomposed(self.request, state=state, context=CTX)
        finally:
            register(original, replace=True)

    def test_unavailable_capability_keeps_optional_gate_fail_safe(self):
        class Broken:
            reads = 0

            @property
            def capabilities(self):
                self.reads += 1
                raise RuntimeError("fixture-private-key")

            def judge(self, query, hits, *, timeout_s):
                return GateResult(hits, None, "ok")

        for enabled in (False, True):
            port = Broken()
            engine = RagEngine(ports=dataclasses.replace(self.engine._ports, passage_gate=port))
            request = self.request.model_copy(update={"use_gate": enabled})
            state = engine.prepare_decomposition(request, context=CTX)
            result = engine.search_decomposed(request, state=state, context=CTX)
            replay = engine.search_decomposed(request, state=state, context=CTX)
            self.assertTrue(all(step.result.hits for step in replay.steps))
            self.assertTrue(all(step.result.gate_status == ("failed" if enabled else "off")
                                for step in result.steps))
            if not enabled:
                self.assertEqual(port.reads, 0)
            self.assertNotIn("fixture-private-key", replay.model_dump_json())

    def test_verification_change_during_execution_stops_before_disclosure(self):
        old = self.engine._ports.fanout_fn

        def change(query, **kw):
            self.engine._ports = dataclasses.replace(self.engine._ports,
                gate_policy=GatePolicy(require_verification=True))
            return old(query, **kw)

        self.engine._ports = dataclasses.replace(self.engine._ports, fanout_fn=change)
        state = self.prepare()
        with self.assertRaises(DecompositionStaleError):
            self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.assertEqual(len(self.calls), 1)

    def test_rerank_policy_change_invalidates_replay(self):
        state = self.prepare()
        self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.engine._ports = dataclasses.replace(self.engine._ports,
            rerank_policy=RerankPolicy(max_candidates=3))
        with self.assertRaises(ScopeError):
            self.engine.search_decomposed(self.request, state=state, context=CTX)

    def test_cancellation_or_deadline_in_final_snapshot_prevents_disclosure(self):
        def run_case(mode):
            state, token = self.prepare(), CancelToken()
            original, calls = self.engine._decomposition_snapshot, []

            def snapshot(*args):
                calls.append(True)
                result = original(*args)
                if len(calls) == 5:
                    if mode == "cancel":
                        token.cancel()
                    else:
                        state.deadline = time.monotonic() - 1
                return result

            error = CancelledError if mode == "cancel" else DeadlineExceededError
            with mock.patch.object(self.engine, "_decomposition_snapshot", snapshot):
                with self.assertRaises(error):
                    self.engine.search_decomposed(self.request, state=state, context=CTX,
                                                  cancel=token)

        for mode in ("cancel", "deadline"):
            with self.subTest(mode=mode):
                run_case(mode)

    def test_deadline_cancellation_and_concurrent_retry_cannot_reissue_a_slot(self):
        state = self.prepare()
        state.deadline = time.monotonic() - 1
        with self.assertRaises(DeadlineExceededError):
            self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.assertEqual(state.candidates_reserved, 0)
        state = self.prepare()
        token = CancelToken()
        token.cancel()
        with self.assertRaises(CancelledError):
            self.engine.search_decomposed(self.request, state=state, context=CTX, cancel=token)
        with state.lock, self.assertRaises(DecompositionBusyError):
            self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.assertEqual(self.calls, [])

    def test_result_mutation_cannot_poison_same_state_replay(self):
        state = self.prepare()
        result = self.engine.search_decomposed(self.request, state=state, context=CTX)
        result.steps[0].result.hits.clear()
        replay = self.engine.search_decomposed(self.request, state=state, context=CTX)
        self.assertTrue(replay.steps[0].result.hits)

    def test_credentials_feed_subquery_gates_and_are_not_saved_in_state(self):
        seen = []

        def gate(query, hits, *, api_key=None):
            seen.append(api_key)
            return [{"route": "include", "hit": h} for h in hits]

        req = self.request.model_copy(update={"use_gate": True})
        state = self.prepare(request=req)
        with mock.patch.object(decide, "gate", gate):
            self.engine.search_decomposed(req, Credentials(typesafe="fixture-private-key"),
                                          state=state, context=CTX)
        self.assertEqual(seen, ["fixture-private-key"] * 3)
        self.assertNotIn("fixture-private-key", repr(state))
        self.assertNotIn(self.request.query, repr(state))

    def test_planner_cannot_widen_schema_urls_steps_text_or_token_budgets(self):
        for value in ({"queries": ["q"], "sources": ["foreign"]},
                      {"queries": ["https://example.invalid/private"]}):
            with self.assertRaises(ValidationError):
                SubqueryPlan.model_validate(value)
        for policy, planner in (
            (DecompositionPolicy(max_subqueries=2), Planner()),
            (DecompositionPolicy(max_total_query_chars=10), Planner()),
            (DecompositionPolicy(max_planner_tokens=5), Planner()),
        ):
            engine = RagEngine(ports=dataclasses.replace(self.engine._ports,
                decomposition_policy=policy, query_planner=planner))
            with self.assertRaises(DecompositionError):
                engine.prepare_decomposition(self.request, context=CTX)
        self.assertEqual(self.calls, [])

    def test_duplicate_subqueries_do_not_spend_extra_slots(self):
        planner = Planner(("grapple speed", "grapple speed", "escape action"))
        engine = RagEngine(ports=dataclasses.replace(self.engine._ports, query_planner=planner))
        result = engine.search_decomposed(self.request, context=CTX)
        self.assertEqual((len(result.steps), len(self.calls)), (2, 2))

    def test_planner_timeout_is_bounded_and_keeps_capacity_until_it_exits(self):
        release, done = threading.Event(), threading.Event()

        class Slow(Planner):
            def plan(self, request):
                try:
                    release.wait(2)
                    return super().plan(request)
                finally:
                    done.set()

        slow = Slow()
        engine = RagEngine(ports=dataclasses.replace(self.engine._ports, query_planner=slow,
            decomposition_policy=DecompositionPolicy(timeout_s=0.03)))
        try:
            with self.assertRaises(DecompositionError):
                engine.prepare_decomposition(self.request, context=CTX)
            with self.assertRaises(DecompositionError):
                self.prepare()
            self.assertEqual(self.planner.calls, [])
        finally:
            release.set()
            self.assertTrue(done.wait(2))
