"""Two explicit targets retain separate evidence and unknown rule mapping."""

import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from pydantic import ValidationError

from basilisk import api, index, retrieve, settings, store
from basilisk.api import (
    AccessRevokedError,
    AskRequest,
    AuthorizedCorpus,
    CancelledError,
    CancelToken,
    CitationLookupRequest,
    Credentials,
    DecompositionPolicy,
    EvidenceFilter,
    ExecutionBudget,
    ExecutionContext,
    IngestRequest,
    Ports,
    RagEngine,
    RulesetComparisonRequest,
    RulesetRef,
    RulesetTarget,
    ScopeError,
    SearchRequest,
    SourceMetadata,
    SourceVersion,
)
from basilisk.corpora import current_workspace
from basilisk.evidence import current_filters
from tests.test_documents_api import fake_encode, pdf_bytes

CTX = ExecutionContext(workspace="owner", corpus=AuthorizedCorpus.of_notebook("rules"))
OLD = RulesetRef(system="dnd-5e", edition="2014", content_revision="fixture-old")
NEW = RulesetRef(system="dnd-5e", edition="2024", content_revision="fixture-new")


class ComparisonTest(unittest.TestCase):
    def setUp(self):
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
        self.policy = EvidenceFilter(visibility=("public",))
        self.engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None,
            evidence_policy_provider=lambda c: self.policy,
            source_metadata_provider=lambda id, c: SourceMetadata(visibility="public"),
            access_authorizer=lambda r, c: True))
        self.docs = []
        for ref, color in ((OLD, "red"), (NEW, "blue")):
            data = pdf_bytes([f"Synthetic Shield rule. The fixture outcome is {color}. " * 8])
            self.docs.append(self.engine.ingest(IngestRequest(notebook="rules", title="Shield",
                ruleset=ref), data, context=CTX))
        self.request = RulesetComparisonRequest(query="Compare the Shield fixture rule",
            notebook="rules", left=RulesetTarget(ruleset=OLD), right=RulesetTarget(ruleset=NEW),
            use_intent=False, content_only=True, k=10)

    def test_two_same_named_rules_keep_versions_and_resolvable_chunk_locators_separate(self):
        result = self.engine.compare_rulesets(self.request, context=CTX)
        self.assertEqual((result.left.target.ruleset, result.right.target.ruleset), (OLD, NEW))
        self.assertEqual(result.mapping_status, "unknown")
        self.assertEqual(result.mapping_reason, "no_confirmed_rule_correspondence")
        for side, doc in zip((result.left, result.right), self.docs, strict=True):
            self.assertEqual(side.status, "found")
            self.assertTrue(side.source_versions_complete)
            self.assertEqual({h.source for h in side.result.hits}, {doc.doc_id})
            self.assertEqual({p.ruleset for p in side.passages}, {side.target.ruleset})
            self.assertEqual(doc.title, "Shield")
            for passage in side.passages:
                citation = self.engine.lookup_citation(CitationLookupRequest(
                    chunk_id=passage.chunk_id, source_id=passage.source_id,
                    source_version=passage.source_version), context=CTX)
                self.assertIsNotNone(citation)
                self.assertEqual(citation.title, "Shield")
        self.assertNotEqual(result.left.passages[0].source_id, result.right.passages[0].source_id)
        wire = result.model_dump_json()
        self.assertIn('"edition":"2014"', wire)
        self.assertIn('"edition":"2024"', wire)

    def test_all_ranking_modes_and_warm_caches_stay_separate_then_ordinary_query_is_single(self):
        for _ in range(2):
            for mode in ({}, {"vector_only": True}, {"per_source": True}):
                result = self.engine.compare_rulesets(self.request.model_copy(update=mode),
                                                      context=CTX)
                self.assertEqual({h.edition for h in result.left.result.hits}, {"2014"})
                self.assertEqual({h.edition for h in result.right.result.hits}, {"2024"})
        ordinary = self.engine.search(SearchRequest(query="Shield fixture", notebook="rules",
            ruleset=OLD, use_intent=False), context=CTX)
        self.assertEqual({h.source for h in ordinary.hits}, {self.docs[0].doc_id})

    def test_empty_unknown_versions_and_parent_filters_cannot_broaden_a_target(self):
        for selected in ((), (SourceVersion(source_id=self.docs[1].doc_id, version="old"),),
                         (SourceVersion(source_id="missing", version="v1"),)):
            request = self.request.model_copy(update={"right": RulesetTarget(
                ruleset=NEW, source_versions=selected)})
            result = self.engine.compare_rulesets(request, context=CTX)
            self.assertTrue(result.left.result.hits)
            self.assertEqual((result.right.status, result.right.result.hits), ("not_found", []))
        request = self.request.model_copy(update={"evidence_filter": EvidenceFilter(ruleset=OLD)})
        self.assertEqual(self.engine.compare_rulesets(request, context=CTX).right.result.hits, [])
        self.policy = EvidenceFilter(visibility=())
        result = self.engine.compare_rulesets(self.request, context=CTX)
        self.assertEqual((result.left.result.hits, result.right.result.hits), ([], []))

    def test_explicit_version_target_intersects_parent_versions_and_source_grant(self):
        a, b = [SourceVersion(source_id=d.doc_id, version=d.sha256) for d in self.docs]
        request = self.request.model_copy(update={"left": RulesetTarget(ruleset=OLD,
            source_versions=(a,)), "right": RulesetTarget(ruleset=NEW, source_versions=(b,)),
            "evidence_filter": EvidenceFilter(versions=(a,))})
        result = self.engine.compare_rulesets(request, context=CTX)
        self.assertTrue(result.left.result.hits)
        self.assertEqual(result.right.result.hits, [])
        request = self.request.model_copy(update={"sources": [self.docs[0].doc_id]})
        self.assertEqual(self.engine.compare_rulesets(request, context=CTX).right.result.hits, [])

    def test_shared_candidate_budget_and_deadline_do_not_double_for_two_targets(self):
        context = CTX.model_copy(update={"budget": ExecutionBudget(max_k=2)})
        request = self.request.model_copy(update={"k": 1})
        result = self.engine.compare_rulesets(request, context=context)
        self.assertEqual(result.candidates_reserved, 2)
        self.assertEqual((result.left.result.width, result.right.result.width), (1, 1))
        tiny = CTX.model_copy(update={"budget": ExecutionBudget(max_k=1)})
        with self.assertRaises(ScopeError):
            self.engine.compare_rulesets(request, context=tiny)

    def test_scope_change_between_sides_does_not_disclose_first_side(self):
        count = 0

        def fanout(query, **kw):
            nonlocal count
            count += 1
            result = retrieve.fanout_search(query, **kw)
            if count == 2:
                self.policy = EvidenceFilter(visibility=())
            return result

        engine = RagEngine(ports=dataclasses.replace(self.engine._ports, fanout_fn=fanout))
        with self.assertRaises(AccessRevokedError):
            engine.compare_rulesets(self.request, context=CTX)

    def test_comparison_never_invokes_query_planner_or_broad_compare_flag(self):
        planner = mock.Mock(plan=mock.Mock(side_effect=AssertionError("unexpected planner")))
        calls = []

        def fanout(query, **kw):
            calls.append(kw)
            return retrieve.fanout_search(query, **kw)

        engine = RagEngine(ports=dataclasses.replace(self.engine._ports, query_planner=planner,
            fanout_fn=fanout, decomposition_policy=DecompositionPolicy(max_total_candidates=6)))
        result = engine.compare_rulesets(self.request, context=CTX)
        self.assertEqual(result.candidates_reserved, 6)
        planner.plan.assert_not_called()
        self.assertEqual([c["ruleset"] for c in calls], [OLD, NEW])
        self.assertTrue(all(not c["compare_editions"] and c["content_only"] for c in calls))

    def test_same_edition_two_explicit_publication_versions_remain_distinct(self):
        same_year = RulesetRef(system="dnd-5e", edition="2014", content_revision="fixture-other")
        doc = self.engine.ingest(IngestRequest(notebook="rules", title="Shield", ruleset=same_year),
            pdf_bytes(["Synthetic Shield rule. Another fixture revision. " * 8]), context=CTX)
        result = self.engine.compare_rulesets(self.request.model_copy(update={
            "right": RulesetTarget(ruleset=same_year)}), context=CTX)
        self.assertEqual({h.source for h in result.right.result.hits}, {doc.doc_id})
        self.assertEqual(result.mapping_status, "unknown")

    def test_missing_or_identical_targets_and_cross_system_requests_are_rejected(self):
        with self.assertRaises(ValidationError):
            RulesetTarget(ruleset=RulesetRef(system="dnd-5e"))
        base = self.request.model_dump()
        for change in ({"right": self.request.left},
                       {"right": RulesetTarget(ruleset=RulesetRef(system="other", edition="1"))},
                       {"ruleset": OLD}, {"compare_editions": True}, {"domain": "all"}):
            with self.assertRaises(ValidationError):
                RulesetComparisonRequest.model_validate({**base, **change})
        with self.assertRaises(ValidationError):
            RulesetComparisonRequest(query="q", left=RulesetTarget(ruleset=OLD),
                right=RulesetTarget(ruleset=OLD, source_versions=(
                    SourceVersion(source_id=self.docs[0].doc_id, version=self.docs[0].sha256),)))

    def test_facade_revalidates_targets_after_model_copy(self):
        request = self.request.model_copy(update={"right": self.request.left})
        with self.assertRaises(ValidationError):
            self.engine.compare_rulesets(request, context=CTX)

    def test_cancellation_inside_final_snapshot_prevents_disclosure(self):
        token = CancelToken()
        original, calls = self.engine._decomposition_snapshot, []

        def snapshot(*args):
            calls.append(True)
            result = original(*args)
            if len(calls) == 4:
                token.cancel()
            return result

        with mock.patch.object(self.engine, "_decomposition_snapshot", snapshot):
            with self.assertRaises(CancelledError):
                self.engine.compare_rulesets(self.request, context=CTX, cancel=token)

    def test_ordinary_ask_still_receives_only_one_edition(self):
        seen = []

        class Provider:
            model = "quote"

            def complete(self, system, prompt):
                seen.append(prompt)
                return "The fixture outcome is red."

        self.engine.ask(AskRequest(query="Shield fixture", notebook="rules", ruleset=OLD,
            use_intent=False), Credentials(), Provider(), context=CTX)
        self.assertIn("red", seen[0])
        self.assertNotIn("blue", seen[0])

    def test_shared_source_id_versions_never_collapse_and_unknown_hash_is_marked(self):
        rows = [store.Row("old-chunk", "Shield fixture", {"sourcebook": "shared",
            "system": "dnd-5e", "edition": "2014", "content_revision": "fixture-old",
            "source_version": "old-bytes", "notebook": "rules", "workspace": "owner",
            "visibility": "public", "page": 1}),
            store.Row("new-chunk", "Shield fixture", {"sourcebook": "shared",
            "system": "dnd-5e", "edition": "2024", "content_revision": "fixture-new",
            "source_version": "new-bytes", "notebook": "rules", "workspace": "owner",
            "visibility": "public", "page": 1})]
        live = store.ExactStore("synthetic", np.ones((2, 2), dtype=np.float32), rows)

        def view():
            return live.select_workspace(current_workspace()).select_evidence(current_filters())

        request = self.request.model_copy(update={"left": RulesetTarget(ruleset=OLD,
            source_versions=(SourceVersion(source_id="shared", version="old-bytes"),)),
            "right": RulesetTarget(ruleset=NEW,
                source_versions=(SourceVersion(source_id="shared", version="new-bytes"),))})
        with mock.patch.object(api, "open_index", view), \
                mock.patch.object(retrieve, "open_index", view), \
                mock.patch.object(index, "load_encoder", return_value=(None,
                    lambda texts: np.ones((len(texts), 2), dtype=np.float32))):
            result = self.engine.compare_rulesets(request, context=CTX)
            self.assertEqual((result.left.passages[0].source_id,
                              result.right.passages[0].source_id),
                             ("shared", "shared"))
            self.assertEqual((result.left.passages[0].source_version,
                              result.right.passages[0].source_version), ("old-bytes", "new-bytes"))
            self.assertNotEqual(result.left.passages[0].chunk_id, result.right.passages[0].chunk_id)
            del rows[0].metadata["source_version"]
            unknown = self.engine.compare_rulesets(self.request, context=CTX)
            self.assertFalse(unknown.left.source_versions_complete)
            self.assertIsNone(unknown.left.passages[0].source_version)

    def test_edition_is_never_inferred_from_source_name(self):
        unknown = self.engine.ingest(IngestRequest(notebook="rules", title="handbook2024ru"),
            pdf_bytes(["Shield fixture. Unknown edition document. " * 8]), context=CTX)
        result = self.engine.compare_rulesets(self.request, context=CTX)
        self.assertNotIn(unknown.doc_id, {h.source for side in (result.left, result.right)
                                        for h in side.result.hits})
