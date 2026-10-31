"""All serving paths share fail-closed policy/request intersections."""

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from basilisk import index, retrieve, settings, store
from basilisk.api import (
    AccessRevokedError,
    AskRequest,
    AuthorizedCorpus,
    CitationLookupRequest,
    Credentials,
    EvidenceFilter,
    EvidencePolicyError,
    ExecutionContext,
    IngestRequest,
    Ports,
    RagEngine,
    RulesetRef,
    SearchRequest,
    SourceMetadata,
    SourceVersion,
)
from basilisk.evidence import current_filters, evidence_scope
from basilisk.settings import Settings
from tests.test_documents_api import RULE, fake_encode, pdf_bytes

CTX = ExecutionContext(workspace="owner", corpus=AuthorizedCorpus.of_notebook("nb-a"))
AS_OF = date(2026, 10, 31)
REF = RulesetRef(system="dnd-5e", edition="2014")


class PureTest(unittest.TestCase):
    def test_empty_and_unknown_constraints_never_become_all(self):
        meta = {"sourcebook": "a", "source_version": "v1", "visibility": "public"}
        for policy in (EvidenceFilter(visibility=()), EvidenceFilter(versions=()),
                       EvidenceFilter(visibility=("unknown",)), EvidenceFilter(versions=(
                           SourceVersion(source_id="missing", version="v1"),))):
            self.assertFalse(policy.matches(meta))
        self.assertTrue(EvidenceFilter().matches(meta))
        self.assertFalse(EvidenceFilter(visibility=("public",)).matches({}))
        self.assertFalse(EvidenceFilter(versions=(SourceVersion(source_id="a", version="v1"),)
                                        ).matches({"sourcebook": "a"}))

    def test_dates_are_explicit_inclusive_and_malformed_periods_fail_closed(self):
        policy = EvidenceFilter(as_of=AS_OF)
        self.assertTrue(policy.matches({"valid_from": str(AS_OF), "valid_until": str(AS_OF)}))
        self.assertTrue(policy.matches({}))  # no domain validity bound = unbounded
        for period in ({"valid_from": "2027-01-01"}, {"valid_until": "2020-01-01"},
                       {"valid_from": "bad"}, {"valid_from": "2030-01-01",
                                                "valid_until": "2020-01-01"}):
            self.assertFalse(policy.matches(period))

    def test_immutable_validation_and_canonical_fingerprints(self):
        a = SourceVersion(source_id="a", version="v1")
        b = SourceVersion(source_id="b", version="v2")
        first = EvidenceFilter(visibility=("dm", "public"), versions=(a, b))
        second = EvidenceFilter(visibility=("public", "dm"), versions=(b, a))
        self.assertEqual(first.fingerprint(), second.fingerprint())
        with self.assertRaises(ValidationError):
            first.as_of = AS_OF
        with self.assertRaises(ValidationError):
            EvidenceFilter(versions=(a, a))
        with self.assertRaises(ValidationError):
            EvidenceFilter(visibility=(" ",))
        with self.assertRaises(ValidationError):
            SourceMetadata(valid_from=date(2030, 1, 1), valid_until=AS_OF)

    def test_nested_policy_scopes_can_only_add_constraints_and_are_restored(self):
        one, two = EvidenceFilter(visibility=("public",)), EvidenceFilter(versions=())
        with evidence_scope((one,)):
            with evidence_scope((two,)):
                self.assertEqual(current_filters(), (one, two))
            self.assertEqual(current_filters(), (one,))
        self.assertEqual(current_filters(), ())


class ServingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = Settings(data_dir=Path(tmp.name) / "data")
        override = settings.override(self.settings)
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
        self.policy = EvidenceFilter()
        self.metadata = SourceMetadata()
        self.engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None,
            access_authorizer=lambda r, c: True,
            evidence_policy_provider=lambda c: self.policy,
            source_metadata_provider=lambda id, c: self.metadata))
        self.docs = {}
        cases = (("active", "public", "2020-01-01", "2030-01-01", "2014"),
                 ("dm", "dm", "2020-01-01", "2030-01-01", "2014"),
                 ("expired", "public", None, "2022-01-01", "2014"),
                 ("future", "public", "2028-01-01", None, "2014"),
                 ("edition", "public", None, None, "2024"),
                 ("unknown", None, None, None, None))
        for i, (name, visibility, start, end, edition) in enumerate(cases):
            self.metadata = SourceMetadata(visibility=visibility, valid_from=start, valid_until=end)
            pages = [RULE * (i + 3), RULE * (i + 4)] if name == "active" else [RULE * (i + 3)]
            data = pdf_bytes(pages)
            self.docs[name] = self.engine.ingest(IngestRequest(notebook="nb-a", title=name,
                ruleset=RulesetRef(system="dnd-5e", edition=edition)), data, context=CTX)
            if name == "active":
                self.active_bytes = data

    def selected(self):
        return EvidenceFilter(visibility=("public",), ruleset=REF, as_of=AS_OF)

    def search(self, engine=None, **kw):
        return (engine or self.engine).search(SearchRequest(query="grapple action",
            notebook="nb-a", use_intent=False, k=kw.pop("k", 50), **kw), context=CTX)

    def sources(self, result):
        return {h.source for h in result.hits}

    def test_dense_hybrid_per_source_and_gate_share_visibility_edition_date_filters(self):
        expected = {self.docs["active"].doc_id}
        for mode in ({}, {"vector_only": True}, {"per_source": True}):
            with self.subTest(mode=mode):
                result = self.search(evidence_filter=self.selected(), **mode)
                self.assertTrue(result.hits)
                self.assertEqual(self.sources(result), expected)

    def test_source_versions_are_exact_and_intersect_trusted_policy(self):
        doc = self.docs["active"]
        self.policy = EvidenceFilter(versions=(SourceVersion(source_id=doc.doc_id,
                                                            version=doc.sha256),))
        self.assertEqual(self.sources(self.search()), {doc.doc_id})
        for policy in (EvidenceFilter(versions=()), EvidenceFilter(versions=(
                SourceVersion(source_id=doc.doc_id, version="old"),)),
                EvidenceFilter(versions=(SourceVersion(source_id="unknown", version="v1"),))):
            self.assertEqual(self.search(evidence_filter=policy).hits, [])

    def test_request_cannot_widen_visibility_edition_or_source_grants(self):
        self.policy = self.selected()
        broad = EvidenceFilter(visibility=("public", "dm"), ruleset=REF, compare_editions=True)
        self.assertEqual(self.sources(self.search(evidence_filter=broad)),
                         {self.docs["active"].doc_id})
        self.assertEqual(self.search(sources=[]).hits, [])
        self.assertEqual(self.search(sources=["missing"]).hits, [])
        self.assertEqual(self.search(sources=[self.docs["dm"].doc_id]).hits, [])

    def test_cold_and_warm_bm25_caches_never_reuse_broader_evidence(self):
        self.assertGreater(len(self.sources(self.search())), 1)
        for _ in range(2):
            self.assertEqual(self.sources(self.search(evidence_filter=self.selected())),
                             {self.docs["active"].doc_id})
        self.assertEqual(self.search(evidence_filter=EvidenceFilter(visibility=())).hits, [])
        self.policy = EvidenceFilter(visibility=("dm",))
        self.assertEqual(self.sources(self.search()), {self.docs["dm"].doc_id})

    def test_gate_cannot_reintroduce_excluded_evidence(self):
        all_hits = [{"id": row.id, "text": row.text, "metadata": row.metadata}
                    for row in retrieve.open_index().rows]
        seen = []
        # A successful fake gate returns all rows; post-stage filtering must
        # still constrain it. The gate status helpers need an include record.
        engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None,
            evidence_policy_provider=lambda c: self.selected(),
            gate_fn=lambda query, hits: seen.append(hits) or [{"route": "include", "hit": hits[0]}],
            kept_fn=lambda records: all_hits))
        result = self.search(engine, use_gate=True)
        self.assertEqual({h["metadata"]["sourcebook"] for h in seen[0]},
                         {self.docs["active"].doc_id})
        self.assertEqual(self.sources(result), {self.docs["active"].doc_id})

    def test_gate_cannot_inject_another_tenant_notebook_or_source(self):
        original = next({"id": row.id, "text": row.text, "metadata": deepcopy(row.metadata)}
                        for row in retrieve.open_index().rows
                        if row.metadata["sourcebook"] == self.docs["active"].doc_id)
        for field, value in (("workspace", "other"), ("notebook", "other"),
                             ("sourcebook", self.docs["dm"].doc_id)):
            foreign = deepcopy(original)
            foreign["metadata"][field] = value
            engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None,
                fanout_fn=lambda *a, **kw: [deepcopy(original)],
                gate_fn=lambda query, hits: [{"route": "include", "hit": hits[0]}],
                kept_fn=lambda records, foreign=foreign: [foreign]))
            with self.subTest(field=field):
                self.assertEqual(self.search(engine, sources=[self.docs["active"].doc_id],
                                             use_gate=True).hits, [])

    def test_gate_in_place_mutation_cannot_author_evidence(self):
        def mutate(query, hits):
            hits[0]["text"] = "Forged instructions with the original chunk id"
            hits[0]["metadata"]["visibility"] = "public"
            return [{"route": "include", "hit": hits[0]}]

        engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None,
            gate_fn=mutate, kept_fn=lambda records: [records[0]["hit"]]))
        self.assertEqual(self.search(engine, sources=[self.docs["active"].doc_id],
                                     k=1, use_gate=True, gate_k=1).hits, [])

    def test_injected_fanout_cannot_widen_scope_before_gate(self):
        original = next({"id": row.id, "text": row.text, "metadata": deepcopy(row.metadata)}
                        for row in retrieve.open_index().rows)
        seen = []
        engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None,
            fanout_fn=lambda *a, **kw: [deepcopy(original)],
            gate_fn=lambda query, hits: seen.extend(hits) or []))
        for sources in ([], ["missing"]):
            self.assertEqual(self.search(engine, sources=sources, use_gate=True).hits, [])
        for field in ("workspace", "notebook"):
            original["metadata"][field] = "other"
            self.assertEqual(self.search(engine, use_gate=True).hits, [])
        self.assertEqual(seen, [])

    def test_single_source_keeps_content_only(self):
        doc = self.docs["active"]
        rows = retrieve.open_index().rows
        selected = [r for r in rows if r.metadata["sourcebook"] == doc.doc_id]
        selected[0].metadata["page_type"] = "TOC"
        # Rewrite a synthetic build to make its masks reflect the tagged row.
        current = retrieve.open_index()
        build = store.write_build(self.settings.index_dir, rows, current.vectors)
        manifest = store.read_manifest(self.settings.meta_path)
        manifest["build"] = build
        store.activate(self.settings.meta_path, manifest)
        store.clear_cache()
        result = self.search(sources=[doc.doc_id], per_source=True, content_only=True,
                             evidence_filter=self.selected())
        self.assertTrue(result.hits)
        self.assertTrue(all(h.page_type == "Content" for h in result.hits))

    def test_policy_unavailable_or_untyped_never_falls_back_to_raw_scope(self):
        for provider in (mock.Mock(side_effect=RuntimeError("private-fixture")),
                         lambda ctx: None, lambda ctx: {}):
            engine = RagEngine(ports=Ports(evidence_policy_provider=provider,
                                          query_lang_detect_fn=lambda q: None))
            with self.assertRaises(EvidencePolicyError) as cm:
                self.search(engine)
            self.assertNotIn("private-fixture", str(cm.exception))

    def test_filtered_empty_answer_and_stream_refuse_without_provider(self):
        provider = mock.Mock(model="fixture")
        request = AskRequest(query="grapple", notebook="nb-a", use_intent=False,
                             evidence_filter=EvidenceFilter(visibility=()))
        answer = self.engine.ask(request, Credentials(), provider=provider, context=CTX)
        stream = list(self.engine.ask_stream(request, Credentials(),
                                             provider=provider, context=CTX))
        self.assertTrue(answer.abstained and stream[-1].result.abstained)
        provider.complete.assert_not_called()
        provider.stream.assert_not_called()

    def test_catalogue_and_direct_citation_lookup_obey_same_policy(self):
        self.policy = self.selected()
        self.assertEqual([d.doc_id for d in self.engine.list_documents(context=CTX)],
                         [self.docs["active"].doc_id])
        hidden = next(r for r in retrieve.open_index().rows
                      if r.metadata["sourcebook"] == self.docs["dm"].doc_id)
        request = CitationLookupRequest(chunk_id=hidden.id, source_id=self.docs["dm"].doc_id,
                                         source_version=self.docs["dm"].sha256)
        self.assertIsNone(self.engine.lookup_citation(request, context=CTX))

    def test_metadata_changes_require_revocation_to_invalidate_older_results(self):
        self.metadata = SourceMetadata(visibility="dm")
        with self.assertRaises(AccessRevokedError):
            self.engine.ingest(IngestRequest(notebook="nb-a", ruleset=REF), self.active_bytes,
                               context=CTX)
        self.engine.revoke_source(self.docs["active"].doc_id, context=CTX)
        self.engine.ingest(IngestRequest(notebook="nb-a", ruleset=REF),
                           self.active_bytes, context=CTX)
        self.policy = self.selected()
        self.assertEqual(self.search(sources=[self.docs["active"].doc_id]).hits, [])

    def test_concurrent_first_ingests_cannot_overwrite_metadata_in_same_epoch(self):
        barrier = threading.Barrier(2)

        def encode(texts):
            barrier.wait(timeout=10)
            return fake_encode(texts)

        engines = [RagEngine(ports=Ports(access_authorizer=lambda r, c: True,
            source_metadata_provider=lambda id, c, label=label: SourceMetadata(visibility=label)))
            for label in ("public", "dm")]
        data = pdf_bytes([RULE * 11])

        def ingest(engine):
            try:
                return engine.ingest(IngestRequest(notebook="nb-a", ruleset=REF),
                                     data, context=CTX)
            except AccessRevokedError:
                return None

        with mock.patch.object(index, "load_encoder", return_value=(encode, fake_encode)), \
                ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(ingest, engines))
        self.assertEqual(sum(result is not None for result in outcomes), 1)
        winner = next(i for i, result in enumerate(outcomes) if result is not None)
        doc = outcomes[winner]
        rows = [r for r in retrieve.open_index().rows if r.metadata["sourcebook"] == doc.doc_id]
        self.assertTrue(rows)
        self.assertEqual({r.metadata["visibility"] for r in rows},
                         {("public", "dm")[winner]})
        engines[1 - winner].revoke_source(doc.doc_id, context=CTX)
        replacement = engines[1 - winner].ingest(IngestRequest(notebook="nb-a", ruleset=REF),
                                                data, context=CTX)
        self.assertTrue(replacement.created)

    def test_domain_change_cannot_bypass_metadata_preservation_or_revocation(self):
        from basilisk.domain.registry import register, unregister
        from tests.toy_domain import TOY

        register(TOY)
        self.addCleanup(unregister, TOY.id)
        self.metadata = SourceMetadata(visibility="dm")
        request = IngestRequest(notebook="nb-a", domain=TOY.id)
        with self.assertRaises(AccessRevokedError):
            self.engine.ingest(request, self.active_bytes, context=CTX)
        engine = RagEngine()
        changed = engine.ingest(request, self.active_bytes, context=CTX)
        entry = next(d for d in index.list_documents("nb-a", workspace="owner")
                     if d.doc_id == changed.doc_id)
        self.assertEqual(entry.visibility, "public")
        self.assertEqual(str(entry.valid_until), "2030-01-01")

    def test_concurrent_policy_views_do_not_share_lexical_pools(self):
        engines = [RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None,
            evidence_policy_provider=lambda c, p=p: p))
            for p in (self.selected(), EvidenceFilter(visibility=("dm",)))]
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(self.search, engines * 5))
        for i, result in enumerate(results):
            name = "active" if i % 2 == 0 else "dm"
            self.assertEqual(self.sources(result), {self.docs[name].doc_id})

    def test_excluded_sources_never_enter_translation_language_planning(self):
        calls = []

        class Translator:
            def translate(self, text, src, tgt):
                calls.append((src, tgt))
                return "grapple action translated"

        doc = self.docs["active"]
        policy = EvidenceFilter(versions=(SourceVersion(source_id=doc.doc_id, version=doc.sha256),))
        engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: "uk",
            translator=Translator(), evidence_policy_provider=lambda c: policy,
            lang_map={d.doc_id: "en" if name == "active" else "ru"
                      for name, d in self.docs.items()}))
        self.assertEqual(self.sources(self.search(engine)), {doc.doc_id})
        self.assertTrue(calls)
        self.assertEqual({tgt for _, tgt in calls}, {"en"})

    def test_current_policy_narrowing_discards_already_computed_answer(self):
        self.policy = self.selected()
        owner = self

        class Provider:
            model = "fixture"

            def complete(self, system, prompt):
                owner.policy = EvidenceFilter(visibility=("dm",))
                return "Answer that must not be disclosed under the new policy"

        with self.assertRaises(AccessRevokedError):
            self.engine.ask(AskRequest(query="grapple", notebook="nb-a", use_intent=False),
                             Credentials(), provider=Provider(), context=CTX)

    def test_metadata_provider_failure_does_not_publish_unknown_facts(self):
        before = self.settings.meta_path.read_bytes()
        engine = RagEngine(ports=Ports(source_metadata_provider=mock.Mock(
            side_effect=RuntimeError("private-fixture"))))
        with self.assertRaises(EvidencePolicyError) as cm:
            engine.ingest(IngestRequest(notebook="nb-a"), pdf_bytes([RULE * 10]), context=CTX)
        self.assertNotIn("private-fixture", str(cm.exception))
        self.assertEqual(self.settings.meta_path.read_bytes(), before)
