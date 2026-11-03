"""Public facade basilisk.api (TZ C10.1): DTOs, error codes, mapping.

Everything external is faked through Ports / an injected provider — no
index, no models, no paid API calls.
"""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import citations, llm, settings
from basilisk.api import (
    AskRequest,
    AuthorizedCorpus,
    ExecutionContext,
    IndexNotReadyError,
    IngestRequest,
    MissingCredentialsError,
    Ports,
    ProviderError,
    RagEngine,
    RetrievalError,
    ScannedDocumentError,
    SearchRequest,
    UnknownDomainError,
    _citation,
    _document_info,
    _hit,
    build_default_ocr_engine,
)
from basilisk.credentials import Credentials
from basilisk.index import IndexedDocument
from basilisk.ingest import IngestResult, ScannedPdfError
from basilisk.settings import Settings

LIBRARY = ExecutionContext.local()

HITS = [{"id": "srd51-p74-0", "text": "Grappling ...", "score": 0.87,
         "metadata": {"sourcebook": "srd51", "page": 74,
                      "page_type": "Content", "lang": "en"}}]


class Recorder(llm.LLMProvider):
    model = "fake-1"

    def __init__(self, fail=False):
        self.fail, self.system_prompt = fail, None

    def complete(self, system_prompt, user_prompt):
        if self.fail:
            raise RuntimeError("upstream 503")
        self.system_prompt = system_prompt
        return "Grappling uses Athletics. Sources: [srd51, p.74]"


def engine(seen=None, hits=HITS, raise_exc=None, **ports):
    def fanout(query, **kw):
        if seen is not None:
            seen.update(kw)
        if raise_exc:
            raise raise_exc
        return list(hits)

    return RagEngine(ports=Ports(fanout_fn=fanout,
                                 query_lang_detect_fn=lambda q: "en",
                                 **ports))


class DtoTest(unittest.TestCase):
    def test_validation_at_the_boundary(self):
        for bad in ({"query": "   "}, {"query": "q", "k": 0},
                    {"query": "q", "k": 51}, {"query": "q", "oops": 1},
                    {"query": "x" * 2001}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                SearchRequest(**bad)
        with self.assertRaises(ValidationError):
            AskRequest(query="q", provider="nope")

    def test_requests_are_frozen_and_have_json_schema(self):
        r = SearchRequest(query="q")
        with self.assertRaises(ValidationError):
            r.query = "x"
        schema = AskRequest.model_json_schema()
        self.assertEqual(schema["properties"]["provider"]["enum"],
                         ["gemini", "groq", "anthropic", "openai"])


class SearchTest(unittest.TestCase):
    def test_hits_and_debug_fields_are_mapped(self):
        seen = {}
        res = engine(seen).search(SearchRequest(query="grapple?",
                                                use_intent=False), context=LIBRARY)
        self.assertEqual(res.domain, "dnd-5e")
        self.assertEqual(seen["system"], "dnd-5e")
        h = res.hits[0]
        self.assertEqual((h.id, h.source, h.page, h.page_type, h.lang),
                         ("srd51-p74-0", "srd51", 74, "Content", "en"))
        self.assertAlmostEqual(h.score, 0.87)
        self.assertEqual((res.k, res.width, res.query_lang), (5, 5, "en"))
        self.assertIsNone(res.gate_total)

    def test_all_domains_and_sources_pass_through(self):
        seen = {}
        res = engine(seen).search(SearchRequest(
            query="q", domain="ALL", sources=["srd51"], use_intent=False), context=LIBRARY)
        self.assertIsNone(res.domain)
        self.assertIsNone(seen["system"])
        self.assertEqual(seen["sourcebooks"], ["srd51"])

    def test_unknown_domain_has_code(self):
        with self.assertRaises(UnknownDomainError) as cm:
            engine().search(SearchRequest(query="q", domain="nope"), context=LIBRARY)
        self.assertEqual(cm.exception.code, "UNKNOWN_DOMAIN")

    def test_missing_manifest_is_index_not_ready(self):
        err = RuntimeError("index manifest missing or invalid at /x")
        with self.assertRaises(IndexNotReadyError):
            engine(raise_exc=err).search(SearchRequest(query="q",
                                                       use_intent=False), context=LIBRARY)

    def test_other_retrieval_failure_is_retrieval_error(self):
        with self.assertRaises(RetrievalError) as cm:
            engine(raise_exc=KeyError("x")).search(
                SearchRequest(query="q", use_intent=False), context=LIBRARY)
        self.assertEqual(cm.exception.code, "RETRIEVAL_ERROR")

    def test_gate_summary(self):
        gate = lambda q, hits: [{"hit": h, "route": "include"} for h in hits]
        res = engine(gate_fn=gate).search(SearchRequest(
            query="q", use_intent=False, use_gate=True), context=LIBRARY)
        self.assertEqual((res.gate_total, res.gate_kept), (1, 1))


class AskTest(unittest.TestCase):
    def test_answer_with_injected_provider(self):
        p = Recorder()
        res = engine().ask(AskRequest(query="grapple?", use_intent=False),
                           Credentials(), provider=p, context=LIBRARY)
        self.assertIn("Athletics", res.answer)
        self.assertEqual((res.provider, res.model), ("gemini", "fake-1"))
        self.assertGreaterEqual(res.latency_ms, 0)
        self.assertIn("Dungeon Master", p.system_prompt)
        self.assertEqual(res.hits[0].source, "srd51")

    def test_missing_key_fails_before_retrieval(self):
        seen = {}
        with self.assertRaises(MissingCredentialsError) as cm:
            engine(seen).ask(AskRequest(query="q", provider="groq"),
                             Credentials(gemini="g"), context=LIBRARY)
        self.assertEqual(cm.exception.code, "MISSING_API_KEY")
        self.assertEqual(seen, {})

    def test_provider_failure_is_provider_error(self):
        with self.assertRaises(ProviderError) as cm:
            engine().ask(AskRequest(query="q", use_intent=False),
                         Credentials(), provider=Recorder(fail=True), context=LIBRARY)
        self.assertEqual(cm.exception.code, "PROVIDER_ERROR")


OCR_META = {"sourcebook": "scan", "page": 3,
            "page_type": "Content", "lang": "en", "ocr": True,
            "ocr_engine": "rapidocr", "ocr_engine_version": "1.2.3",
            "ocr_confidence": 0.55, "ocr_quality": "low", "ocr_lines": 9,
            "ocr_lang": "eslav"}
OCR_HITS = [{"id": "scan-p3-0", "text": "Grappling rules.", "score": 0.8,
             "metadata": dict(OCR_META)}]


class OcrRecorder(llm.LLMProvider):
    model = "fake-1"

    def complete(self, system_prompt, user_prompt):
        return "Grappling uses Athletics. Sources: [scan, p.3]"


class OcrProvenanceApiTest(unittest.TestCase):
    def test_hit_maps_ocr_fields(self):
        hit = _hit(OCR_HITS[0])
        self.assertIs(hit.ocr, True)
        self.assertEqual(
            (hit.ocr_engine, hit.ocr_engine_version, hit.ocr_confidence,
             hit.ocr_quality, hit.ocr_lang),
            ("rapidocr", "1.2.3", 0.55, "low", "eslav"))

    def test_old_hit_defaults_to_not_ocr(self):
        hit = _hit(HITS[0])
        self.assertIs(hit.ocr, False)
        self.assertIsNone(hit.ocr_quality)

    def test_citation_maps_ocr_fields(self):
        source = citations.Citation(
            marker="[scan, p.iii]", chunk_id="scan-p3-0", source_id="scan",
            title="scan", page_label="iii", section=None, quote="q", bbox=None,
            ocr=True, ocr_engine="rapidocr", ocr_engine_version="1.2.3",
            ocr_confidence=0.55, ocr_quality="low", ocr_lang="eslav")
        out = _citation(source)
        self.assertEqual(
            (out.ocr, out.ocr_engine, out.ocr_engine_version, out.ocr_confidence,
             out.ocr_quality, out.ocr_lang),
            (True, "rapidocr", "1.2.3", 0.55, "low", "eslav"))

    def test_document_info_maps_ocr_page_counts(self):
        doc = IndexedDocument(doc_id="scan", notebook="nb-1", sha256="h" * 64,
                              chunks=2, lang="en", ocr_pages=2,
                              ocr_low_quality_pages=1)
        info = _document_info(doc)
        self.assertEqual((info.ocr_pages, info.ocr_low_quality_pages), (2, 1))

    def test_low_quality_citation_yields_a_notice(self):
        res = engine(hits=OCR_HITS).ask(
            AskRequest(query="grapple?", use_intent=False), Credentials(),
            provider=OcrRecorder(), context=LIBRARY)
        self.assertEqual(len(res.notices), 1)
        notice = res.notices[0]
        self.assertEqual(
            (notice.code, notice.source_id, notice.page_label, notice.chunk_id),
            ("OCR_LOW_QUALITY", "scan", "3", "scan-p3-0"))
        self.assertIn("recognized by OCR", notice.message)
        self.assertEqual(res.citations[0].ocr_quality, "low")


class DomainsAndStatusTest(unittest.TestCase):
    def test_list_domains(self):
        (d,) = RagEngine().list_domains()
        self.assertEqual((d.id, d.grounding), ("dnd-5e", "loose"))
        self.assertEqual(d.query_languages, ["uk", "ru", "en"])

    def test_status_reads_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Settings(data_dir=Path(tmp))
            with settings.override(s):
                self.assertFalse(RagEngine().status().index_ready)
                s.meta_path.parent.mkdir(parents=True)
                s.meta_path.write_text(json.dumps({"count": 12}))
                st = RagEngine().status()
        self.assertTrue(st.index_ready)
        self.assertEqual((st.index_chunks, st.domains), (12, ["dnd-5e"]))


class DefaultOcrEngineTest(unittest.TestCase):
    """build_default_ocr_engine gates on settings and the optional package."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)

    def settings(self, **kw):
        return Settings(data_dir=self.data, **kw)

    def test_disabled_never_probes_the_package(self):
        with mock.patch("basilisk.ocr.ocr_available") as available:
            self.assertIsNone(
                build_default_ocr_engine(self.settings(ocr_enabled=False)))
        available.assert_not_called()

    def test_missing_package_returns_none(self):
        with mock.patch("basilisk.ocr.ocr_available", return_value=False):
            self.assertIsNone(build_default_ocr_engine(self.settings()))

    def test_available_builds_the_sandbox_from_settings(self):
        models = self.data / "models"
        with mock.patch("basilisk.ocr.ocr_available", return_value=True):
            engine = build_default_ocr_engine(self.settings(
                ocr_model_dir=models, ocr_threads=2, ocr_page_timeout_s=7,
                ocr_cpu_s=11, ocr_memory_mb=256))
        self.assertIsNotNone(engine)
        assert engine is not None
        self.assertEqual(engine.model_dir, str(models.resolve()))
        self.assertEqual((engine.threads, engine.page_timeout_s,
                          engine.cpu_s, engine.memory_mb), (2, 7, 11, 256))
        # Constructing starts no child: no model is loaded or downloaded.
        self.assertIsNone(engine._proc)
        engine.close()


class FakeOcrEngine:
    def __init__(self):
        self.closed = 0

    def recognize(self, frame):
        return []

    def close(self):
        self.closed += 1


class IngestOcrWiringTest(unittest.TestCase):
    """RagEngine.ingest owns the default engine: passes it, always closes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = settings.override(Settings(data_dir=Path(tmp.name) / "data"))
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        self.context = ExecutionContext.local(
            AuthorizedCorpus.of_notebook("nb-1"))
        self.req = IngestRequest(notebook="nb-1")
        self.content = b"%PDF-1.7\n"
        self.sha = hashlib.sha256(self.content).hexdigest()

    def _upload(self, engine, error=None):
        parsed = IngestResult(doc_id="doc-x", sha256=self.sha, title="t",
                              pages=1, chunks=[{"text": "x"}],
                              source_version=self.sha)
        doc = IndexedDocument(doc_id="doc-x", notebook="nb-1", sha256=self.sha,
                              chunks=1, lang="en", title="t",
                              domain="dnd-5e", pages=1)
        with mock.patch("basilisk.api.build_default_ocr_engine",
                        return_value=engine) as build, \
                mock.patch("basilisk.ingest.ingest_document") as parse, \
                mock.patch("basilisk.index.list_documents",
                           return_value=[]), \
                mock.patch("basilisk.index.add_document", return_value=doc):
            if error is not None:
                parse.side_effect = error
            else:
                parse.return_value = parsed
            out = RagEngine().ingest(self.req, self.content,
                                     context=self.context)
        return out, build, parse

    def test_no_engine_keeps_the_old_path(self):
        out, build, parse = self._upload(None)
        self.assertEqual(out.chunks, 1)
        build.assert_called_once()
        self.assertIsNone(parse.call_args.kwargs["ocr_engine"])

    def test_budgets_come_from_the_same_settings(self):
        _, _, parse = self._upload(None)
        s = settings.get_settings()
        self.assertEqual(
            (parse.call_args.kwargs["ocr_dpi"],
             parse.call_args.kwargs["ocr_max_pixels"],
             parse.call_args.kwargs["ocr_max_pages"]),
            (s.ocr_dpi, s.ocr_max_pixels, s.ocr_max_pages))

    def test_engine_is_passed_and_closed_exactly_once(self):
        fake = FakeOcrEngine()
        _, _, parse = self._upload(fake)
        self.assertIs(parse.call_args.kwargs["ocr_engine"], fake)
        self.assertEqual(fake.closed, 1)

    def test_engine_is_closed_when_parsing_fails(self):
        fake = FakeOcrEngine()
        with self.assertRaises(ScannedDocumentError):
            self._upload(fake, error=ScannedPdfError("mostly scans"))
        self.assertEqual(fake.closed, 1)


if __name__ == "__main__":
    unittest.main()
