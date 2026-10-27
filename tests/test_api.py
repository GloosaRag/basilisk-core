"""Public facade basilisk.api (TZ C10.1): DTOs, error codes, mapping.

Everything external is faked through Ports / an injected provider — no
index, no models, no paid API calls.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm, settings
from basilisk.api import (
    AskRequest,
    ExecutionContext,
    IndexNotReadyError,
    MissingCredentialsError,
    Ports,
    ProviderError,
    RagEngine,
    RetrievalError,
    SearchRequest,
    UnknownDomainError,
)
from basilisk.credentials import Credentials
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
            AskRequest(query="q", provider="openai")

    def test_requests_are_frozen_and_have_json_schema(self):
        r = SearchRequest(query="q")
        with self.assertRaises(ValidationError):
            r.query = "x"
        schema = AskRequest.model_json_schema()
        self.assertEqual(schema["properties"]["provider"]["enum"],
                         ["gemini", "groq"])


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


if __name__ == "__main__":
    unittest.main()
