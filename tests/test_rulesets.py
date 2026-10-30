"""Explicit ruleset identity and pre-ranking edition isolation (P02.M03.S01.T01)."""

from __future__ import annotations

import dataclasses
import unittest
from unittest import mock

import numpy as np
from pydantic import ValidationError

from basilisk import citations, index, ingest, retrieve
from basilisk.adapters.dnd5e import ADAPTER
from basilisk.api import (
    AskRequest,
    Credentials,
    ExecutionContext,
    IngestRequest,
    Ports,
    RagEngine,
    RulesetRef,
    SearchRequest,
    StreamDone,
)
from basilisk.cli import _request, build_parser
from basilisk.store import ExactStore, Row
from tests import test_documents_api as documents_api
from tests.test_api import Recorder
from tests.test_cli import run as run_cli
from tests.test_ingest_document import RULE, pdf_bytes


def mixed_store():
    # Different editions may share a source id: filtering by book is insufficient.
    rows = [
        Row("new", "grapple new rules", {"system": "dnd-5e", "edition": "2024",
            "sourcebook": "mixed", "page": 1, "content_revision": "srd-5.2"}),
        Row("old", "grapple old rules", {"system": "dnd-5e", "edition": "2014",
            "sourcebook": "mixed", "page": 2, "content_revision": "srd-5.1",
            "rules_pack_version": "1.0"}),
        Row("unknown", "grapple handbook2024ru", {"system": "dnd-5e",
            "sourcebook": "handbook2024ru", "lang": "ru", "page": 3}),
        Row("private", "grapple private rules", {"system": "dnd-5e",
            "edition": "2014", "sourcebook": "private", "notebook": "other"}),
        Row("other", "grapple different system", {"system": "other",
            "edition": "2014", "sourcebook": "other"}),
    ]
    # The forbidden edition would win a top-1 search without pre-filtering.
    return ExactStore("build-1", np.array([[1., 0.], [0., 1.], [1., 0.],
        [1., 0.], [1., 0.]], dtype=np.float32), rows)


class RulesetIdentityTest(unittest.TestCase):
    def test_versions_are_separate_frozen_fields(self):
        ref = RulesetRef(system="dnd-5e", edition="2014",
                         content_revision="srd-5.1", rules_pack_version="1.0")
        self.assertEqual(RulesetRef.model_validate_json(ref.model_dump_json()), ref)
        with self.assertRaises(ValidationError):
            ref.edition = "2024"
        for field in ("edition", "content_revision", "rules_pack_version"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                RulesetRef(system="dnd-5e", **{field: " "})

    def test_unknown_edition_is_valid_source_metadata_but_not_a_selection(self):
        ref = RulesetRef(system="dnd-5e")
        self.assertIsNone(ref.edition)
        with self.assertRaises(ValidationError):
            SearchRequest(query="grapple", ruleset=ref)
        with self.assertRaises(ValidationError):
            SearchRequest(query="grapple", compare_editions=True)

    def test_cli_builds_the_same_explicit_request(self):
        args = build_parser().parse_args(["search", "grapple", "--edition", "2014",
            "--content-revision", "srd-5.1", "--rules-pack-version", "1.0"])
        req = _request(SearchRequest, args)
        self.assertEqual(req.ruleset, RulesetRef(system="dnd-5e", edition="2014",
            content_revision="srd-5.1", rules_pack_version="1.0"))

    def test_cli_unknown_domain_with_edition_is_a_normal_usage_error(self):
        code, _, error = run_cli("search", "grapple", "--domain", "missing",
                                  "--edition", "2014")
        self.assertEqual(code, 2)
        self.assertIn("UNKNOWN_DOMAIN", error)
        self.assertNotIn("Traceback", error)


class RulesetRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.store = mixed_store()
        self.ref = RulesetRef(system="dnd-5e", edition="2014")
        retrieve._BM25_CACHE.clear()
        self.addCleanup(retrieve._BM25_CACHE.clear)
        for target, obj, value in (
            ("open_index", retrieve, lambda: self.store),
            ("load_encoder", index, lambda name=None: (None,
                lambda texts: np.array([[1., 0.]] * len(texts), dtype=np.float32))),
            ("_retrieval_text", retrieve, lambda query, system, path: query),
        ):
            patch = mock.patch.object(obj, target, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: "en",
                                           lang_map={"mixed": "en"}))

    def test_every_ranking_mode_prefilters_before_top_k(self):
        for flags in ({}, {"vector_only": True}, {"per_source": True}):
            with self.subTest(flags=flags):
                req = SearchRequest(query="grapple", k=1, ruleset=self.ref,
                                    use_intent=False, **flags)
                result = self.engine.search(req, context=ExecutionContext.local())
                self.assertEqual([h.id for h in result.hits], ["old"])
        self.assertEqual(len(self.store.rows), 5)  # no mutation of the live build

    def test_compare_is_explicit_and_still_excludes_unknown_and_private(self):
        req = SearchRequest(query="grapple", k=10, ruleset=self.ref,
                            compare_editions=True, use_intent=False)
        hits = self.engine.search(req, context=ExecutionContext.local()).hits
        self.assertEqual({h.id for h in hits}, {"old", "new"})
        self.assertEqual({h.edition for h in hits}, {"2014", "2024"})
        old = next(h for h in hits if h.id == "old")
        self.assertEqual((old.system, old.content_revision, old.rules_pack_version),
                          ("dnd-5e", "srd-5.1", "1.0"))

    def test_both_generation_paths_receive_selection_and_passage_versions(self):
        class Capture(Recorder):
            def complete(self, system_prompt, user_prompt):
                self.user_prompt = user_prompt
                return super().complete(system_prompt, user_prompt)

        for streaming in (False, True):
            provider = Capture()
            req = AskRequest(query="grapple", ruleset=self.ref, compare_editions=True,
                             use_intent=False)
            if streaming:
                list(self.engine.ask_stream(req, Credentials(), provider,
                                            context=ExecutionContext.local()))
            else:
                self.engine.ask(req, Credentials(), provider, context=ExecutionContext.local())
            self.assertIn("REQUESTED RULESET", provider.user_prompt)
            self.assertIn("do not blend incompatible editions", provider.user_prompt)
            self.assertIn('"edition": "2014"', provider.user_prompt)
            self.assertIn('"edition": "2024"', provider.user_prompt)
            self.assertIn('"content_revision": "srd-5.1"', provider.user_prompt)
            self.assertIn('"rules_pack_version": "1.0"', provider.user_prompt)

    def test_bm25_cache_does_not_mix_editions_or_unfiltered_queries(self):
        for ref, expected in ((None, {"new", "old", "unknown"}),
                (self.ref, {"old"}), (RulesetRef(system="dnd-5e", edition="2024"),
                {"new"}), (self.ref, {"old"})):
            req = SearchRequest(query="grapple", k=10, ruleset=ref, use_intent=False)
            hits = self.engine.search(req, context=ExecutionContext.local()).hits
            self.assertEqual({h.id for h in hits}, expected)

    def test_compare_cache_cannot_widen_the_next_single_edition_request(self):
        for compare, expected in ((True, {"old", "new"}), (False, {"old"}),
                                  (True, {"old", "new"})):
            req = SearchRequest(query="grapple", k=10, ruleset=self.ref,
                                compare_editions=compare, use_intent=False)
            result = self.engine.search(req, context=ExecutionContext.local())
            self.assertEqual({h.id for h in result.hits}, expected)

    def test_fanout_translates_only_the_selected_edition_languages(self):
        translated = []

        class Translator:
            def translate(self, query, source, target):
                translated.append(target)
                return "grapple"

        self.engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: "uk",
            translator=Translator(), lang_map={"mixed": "en", "handbook2024ru": "ru"}))
        result = self.engine.search(SearchRequest(query="захват", ruleset=self.ref,
            k=1, use_intent=False), context=ExecutionContext.local())
        self.assertEqual([h.id for h in result.hits], ["old"])
        self.assertEqual(translated, ["en"])

    def test_revision_and_pack_version_narrow_and_unknown_does_not_match(self):
        for fields, expected in (({"content_revision": "srd-5.1",
                "rules_pack_version": "1.0"}, ["old"]),
                ({"content_revision": "missing"}, []),
                ({"rules_pack_version": "missing"}, [])):
            ref = RulesetRef(system="dnd-5e", edition="2014", **fields)
            req = SearchRequest(query="grapple", ruleset=ref, use_intent=False)
            hits = self.engine.search(req, context=ExecutionContext.local()).hits
            self.assertEqual([h.id for h in hits], expected)

    def test_empty_source_filter_cannot_widen(self):
        req = SearchRequest(query="grapple", sources=[], ruleset=self.ref)
        self.assertEqual(self.engine.search(req, context=ExecutionContext.local()).hits, [])

    def test_gate_and_generator_never_see_an_injected_wrong_edition(self):
        seen = []
        hits = [{"id": r.id, "text": r.text, "metadata": r.metadata,
                 "score": 1.0} for r in self.store.rows[:3]]
        engine = RagEngine(ports=Ports(fanout_fn=lambda *a, **kw: hits,
            gate_fn=lambda q, h: seen.extend(h) or [],
            query_lang_detect_fn=lambda q: "en"))
        engine.search(SearchRequest(query="grapple", ruleset=self.ref,
            use_gate=True, use_intent=False), context=ExecutionContext.local())
        self.assertEqual({h["id"] for h in seen}, {"old"})

    def test_no_selected_evidence_refuses_without_calling_provider(self):
        provider = Recorder()
        ref = RulesetRef(system="dnd-5e", edition="2014", content_revision="missing")
        request = AskRequest(query="grapple", ruleset=ref, use_intent=False)
        result = self.engine.ask(request, Credentials(), provider,
                                 context=ExecutionContext.local())
        self.assertTrue(result.abstained)
        self.assertIsNone(provider.system_prompt)

    def test_streaming_empty_ruleset_refuses_without_calling_provider(self):
        provider = Recorder()
        ref = RulesetRef(system="dnd-5e", edition="2014", content_revision="missing")
        events = list(self.engine.ask_stream(AskRequest(query="grapple", ruleset=ref,
            use_intent=False), Credentials(), provider, context=ExecutionContext.local()))
        self.assertIsInstance(events[-1], StreamDone)
        self.assertTrue(events[-1].result.abstained)
        self.assertIsNone(provider.system_prompt)

    def test_budget_that_drops_all_rules_evidence_also_refuses_without_generation(self):
        provider = Recorder()
        provider.context_tokens = 1
        result = self.engine.ask(AskRequest(query="grapple", ruleset=self.ref,
            use_intent=False), Credentials(), provider, context=ExecutionContext.local())
        self.assertTrue(result.abstained)
        self.assertIsNone(provider.system_prompt)
        self.assertEqual(result.diagnostics.used_hits, 0)

    def test_citations_keep_system_and_both_version_dimensions(self):
        row = self.store.rows[1]
        found, invalid = citations.resolve("[mixed, p.2]", [{"id": row.id,
            "text": row.text, "metadata": row.metadata}])
        self.assertEqual(invalid, [])
        self.assertEqual((found[0].system, found[0].edition, found[0].content_revision,
                          found[0].rules_pack_version), ("dnd-5e", "2014", "srd-5.1", "1.0"))

    def test_ambiguous_cross_edition_marker_is_not_resolved_to_the_first_passage(self):
        passages = [{"id": row.id, "text": row.text,
                     "metadata": {**row.metadata, "sourcebook": "same", "page": 1}}
                    for row in self.store.rows[:2]]
        marker = "[same, p.1]"
        found, invalid = citations.resolve("The 2024 rule. " + marker, passages)
        self.assertEqual(found, [])
        self.assertEqual(invalid, [marker])
        resolver = citations.StreamResolver(passages)
        self.assertEqual(resolver.feed("The 2024 rule. [same, p."), [])
        self.assertEqual(resolver.feed("1]"), [])


class SourceRulesetTest(unittest.TestCase):
    def test_adapter_title_and_language_do_not_choose_an_edition(self):
        adapter = dataclasses.replace(ADAPTER, edition="2014")
        with mock.patch.object(ingest, "resolve_adapter", return_value=adapter):
            result = ingest.ingest_document(pdf_bytes([RULE * 4]), domain="dnd-5e",
                doc_id="handbook2024ru", title="Player Handbook 2024 RU")
        self.assertIsNone(result.edition)
        self.assertTrue(all(c["edition"] is None for c in result.chunks))

    def test_explicit_source_metadata_reaches_chunks(self):
        ref = RulesetRef(system="dnd-5e", edition="2024",
                         content_revision="srd-5.2", rules_pack_version="2.0")
        result = ingest.ingest_document(pdf_bytes([RULE * 4]), domain="dnd-5e",
                                        doc_id="source", ruleset=ref)
        self.assertEqual((result.edition, result.content_revision,
                          result.rules_pack_version), ("2024", "srd-5.2", "2.0"))
        for chunk in result.chunks:
            self.assertEqual({k: chunk[k] for k in RulesetRef.model_fields}, ref.model_dump())


class RulesetManifestTest(unittest.TestCase):
    setUp = documents_api.DocumentsApiTest.setUp

    def test_changing_only_ruleset_metadata_replaces_instead_of_deduplicating(self):
        engine = RagEngine()
        content = pdf_bytes([RULE * 4])
        ref = RulesetRef(system="dnd-5e", edition="2014", content_revision="v1")
        first = engine.ingest(IngestRequest(notebook="nb", ruleset=ref), content,
                               context=documents_api.in_notebook("nb"))
        changed = ref.model_copy(update={"edition": "2024", "content_revision": "v2"})
        second = engine.ingest(IngestRequest(notebook="nb", ruleset=changed), content,
                                context=documents_api.in_notebook("nb"))
        self.assertTrue(second.created)
        self.assertEqual(first.doc_id, second.doc_id)
        self.assertEqual((second.edition, second.content_revision), ("2024", "v2"))
        third = engine.ingest(IngestRequest(notebook="nb", ruleset=changed), content,
                               context=documents_api.in_notebook("nb"))
        self.assertFalse(third.created)
