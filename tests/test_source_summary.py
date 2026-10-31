"""Versioned source guides are generated derivatives, never broader corpus grants."""

from __future__ import annotations

import dataclasses
import hashlib
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from basilisk import index, retrieve, settings, store
from basilisk.api import (
    AccessRevokedError,
    AuthorizedCorpus,
    CancelledError,
    CancelToken,
    Credentials,
    EvidenceFilter,
    ExecutionBudget,
    ExecutionContext,
    IngestRequest,
    Ports,
    PublicCorpusSpec,
    RagEngine,
    RulesetRef,
    ScopeError,
    SearchRequest,
    SourceSummaryRequest,
)
from basilisk.llm import Completion, LLMProvider
from tests.test_documents_api import RULE, fake_encode, pdf_bytes
from tests.test_public_corpora import LICENSE

CTX = ExecutionContext(workspace="owner", corpus=AuthorizedCorpus.of_notebook("summary"))


class Provider(LLMProvider):
    model = "synthetic-summary-v1"
    def __init__(self):
        self.calls = 0
        self.text = ""
        self.action = lambda: None
    def complete(self, system, user):
        self.calls += 1
        self.action()
        return self.text


class SourceSummaryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        override = settings.override(settings.Settings(data_dir=Path(temp.name)/"data"))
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
        self.allowed = True
        self.engine = RagEngine(ports=Ports(access_authorizer=lambda r,c: self.allowed))
        self.content = pdf_bytes([RULE*6])
        self.document = self.engine.ingest(IngestRequest(notebook="summary"), self.content,
                                           context=CTX)
        self.provider = Provider()
        self.provider.text = ("Generated guide to grappling rules. "
                              f"Sources: [{self.document.doc_id}, p.0]")
        self.request = SourceSummaryRequest(source_id=self.document.doc_id, answer_lang="en")

    def summarize(self, **kwargs):
        return self.engine.source_summary(self.request, Credentials(), provider=self.provider,
                                          context=CTX, **kwargs)

    def test_generated_versioned_references_and_repeat_cache(self):
        first = self.summarize()
        self.assertEqual(first.status, "available")
        self.assertTrue(first.generated)
        self.assertEqual(first.source_version, self.document.sha256)
        self.assertEqual(first.references[0].source_id, self.document.doc_id)
        self.assertEqual(first.references[0].source_version, self.document.sha256)
        self.assertNotIn("Generated guide", first.references[0].quote)
        self.assertEqual(self.summarize(), first)
        self.assertEqual(self.provider.calls, 1)
        first.references.clear()
        self.assertTrue(self.summarize().references)

    def test_no_provider_or_insufficient_text_is_explicit_absence(self):
        missing = self.engine.source_summary(self.request, context=CTX)
        self.assertEqual((missing.status, missing.reason, missing.text),
                         ("unavailable", "provider_unavailable", None))
        tiny = self.engine.ingest(IngestRequest(notebook="summary", format="txt"),
                                  b"Short note.", context=CTX)
        result = self.engine.source_summary(SourceSummaryRequest(source_id=tiny.doc_id),
                                           provider=self.provider, context=CTX)
        self.assertEqual((result.status, result.reason, result.text),
                         ("unavailable", "insufficient_text", None))
        self.assertEqual(self.provider.calls, 0)

    def test_invalid_citation_refusal_or_provider_failure_does_not_invent_summary(self):
        for text in ("No citations", "Not found", "Claims [foreign, p.999]"):
            self.provider.text = text
            result = self.summarize()
            self.assertEqual((result.status, result.text, result.references),
                             ("unavailable", None, []))
        self.provider.action = lambda: (_ for _ in ()).throw(RuntimeError("private secret"))
        result = self.summarize()
        self.assertEqual(result.reason, "provider_failed")
        self.assertNotIn("private secret", result.model_dump_json())

    def test_acl_revoke_blocks_even_a_cached_summary(self):
        self.summarize()
        self.allowed = False
        with self.assertRaises(AccessRevokedError):
            self.summarize()
        self.assertEqual(self.provider.calls, 1)

    def test_read_only_member_does_not_need_export_permission_for_navigation(self):
        actions = []
        def authorize(request, context):
            actions.append(request.action)
            return request.action == "read"
        self.engine = RagEngine(ports=Ports(access_authorizer=authorize))
        self.assertEqual(self.summarize().status, "available")
        self.assertEqual(self.summarize().status, "available")
        self.assertNotIn("export", actions)

    def test_changed_source_version_invalidates_cached_guide_and_references(self):
        old = self.summarize()
        current = store.read_manifest(settings.get_settings().meta_path)
        live = retrieve.open_index()
        rows = [dataclasses.replace(row, metadata={**row.metadata, "source_version": "v2"})
                for row in live.rows]
        documents = current["documents"]
        documents[self.document.doc_id]["source_version"] = "v2"
        with index._write_lock(settings.get_settings().index_dir):
            index._activate_build(settings.get_settings(), rows, live.vectors,
                current["books"], current["languages"], "summary-version-test", documents)
        new = self.summarize()
        self.assertNotEqual(old.source_version, new.source_version)
        self.assertEqual(new.source_version, "v2")
        self.assertTrue(all(ref.source_version == "v2" for ref in new.references))
        self.assertEqual(self.provider.calls, 2)

    def test_concurrent_repeat_single_flight_and_summary_is_not_search_evidence(self):
        entered, release = threading.Event(), threading.Event()
        def wait():
            entered.set()
            if not release.wait(2):
                raise RuntimeError("test release missing")
        self.provider.action = wait
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.summarize)
            self.assertTrue(entered.wait(2))
            second = pool.submit(self.summarize)
            release.set()
            self.assertEqual(first.result(), second.result())
        self.assertEqual(self.provider.calls, 1)
        result = self.engine.search(SearchRequest(query="grapple", notebook="summary",
            use_intent=False), context=CTX)
        self.assertTrue(result.hits)
        self.assertTrue(all("Generated guide" not in hit.text for hit in result.hits))

    def test_cancelled_call_never_generates(self):
        token = CancelToken()
        token.cancel()
        with self.assertRaises(CancelledError):
            self.summarize(cancel=token)
        self.assertEqual(self.provider.calls, 0)

    def test_explicit_passage_count_cannot_exceed_execution_budget(self):
        context = CTX.model_copy(update={"budget": ExecutionBudget(max_k=1)})
        request = SourceSummaryRequest(source_id=self.document.doc_id, max_passages=2)
        with self.assertRaises(ScopeError):
            self.engine.source_summary(request, provider=self.provider, context=context)
        self.assertEqual(self.provider.calls, 0)
        result = self.engine.source_summary(self.request, provider=self.provider, context=context)
        self.assertEqual(result.status, "available")

    def test_live_evidence_policy_tightening_invalidates_cached_output(self):
        self.summarize()
        self.engine._ports = dataclasses.replace(self.engine._ports,
            evidence_policy_provider=lambda context: EvidenceFilter(visibility=("public",)))
        with self.assertRaises(AccessRevokedError):
            self.summarize()
        self.assertEqual(self.provider.calls, 1)

    def test_bounded_sdk_parameters_reach_provider(self):
        calls = []
        text = self.provider.text
        class SDKProvider(LLMProvider):
            def generate(self, messages, **kwargs):
                calls.append(kwargs)
                return Completion(text)
        result = self.engine.source_summary(self.request, provider=SDKProvider(), context=CTX)
        self.assertEqual(result.status, "available")
        self.assertEqual(calls[0]["max_tokens"], 512)
        self.assertGreater(calls[0]["timeout"], 0)
        self.assertLessEqual(calls[0]["timeout"], 15)

    def test_explicit_public_version_guide_never_uses_private_notebook(self):
        self.engine._ports = dataclasses.replace(self.engine._ports,
            public_publication_authorizer=lambda spec, context: True)
        spec = PublicCorpusSpec(name="summary-fixture", version="1",
            source_sha256=hashlib.sha256(self.content).hexdigest(), license=LICENSE,
            ruleset=RulesetRef(system="dnd-5e", edition="2014"))
        library = ExecutionContext(workspace="reader", corpus=AuthorizedCorpus.library())
        self.engine.publish_public(spec, self.content, context=library)
        self.provider.text = f"Generated public guide. Sources: [{spec.source_id}, p.0]"
        result = self.engine.source_summary(SourceSummaryRequest(source_id=spec.source_id),
                                           provider=self.provider, context=library)
        self.assertEqual(result.status, "available")
        self.assertEqual({ref.source_id for ref in result.references}, {spec.source_id})

    def test_source_removed_during_generation_prevents_publication(self):
        self.provider.action = lambda: self.engine.delete_document(self.document.doc_id,
                                                                   context=CTX)
        with self.assertRaises(AccessRevokedError):
            self.summarize()

    def test_wrong_workspace_and_source_grant_do_not_generate(self):
        foreign = ExecutionContext(workspace="foreign", corpus=CTX.corpus)
        with self.assertRaises(AccessRevokedError):
            self.engine.source_summary(self.request, provider=self.provider, context=foreign)
        narrowed = CTX.model_copy(update={"corpus": AuthorizedCorpus.of_notebook("summary", ())})
        with self.assertRaises(ScopeError):
            self.engine.source_summary(self.request, provider=self.provider, context=narrowed)
        self.assertEqual(self.provider.calls, 0)
