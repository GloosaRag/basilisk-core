"""Result diagnostics (TZ C10.2, audit CORE-12).

The fail-safe stages fell back silently: an answer built on the raw query
or ungated passages looked healthy. Diagnostics report degradations,
stage timings, the texts searched per language, the prompt version, the
CONTEXT packing and the caller's request id. Fakes only, no index.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import diagnostics, llm, retrieve
from basilisk.api import (
    AskRequest,
    AuthorizedCorpus,
    ExecutionContext,
    Ports,
    RagEngine,
    SearchRequest,
    TraceContext,
)
from basilisk.credentials import Credentials
from basilisk.domain import get_adapter

LIBRARY = ExecutionContext.local()


def traced(request_id):
    return ExecutionContext(workspace="local", corpus=AuthorizedCorpus.library(),
                            trace=TraceContext(request_id=request_id))

QUERY = "Як працює захоплення?"
BOOKS = {"srd51": "en", "phb": "ru"}


class Translator:
    def __init__(self, fail=()):
        self.fail = set(fail)

    def translate(self, text, src, tgt):
        if tgt in self.fail:
            raise ConnectionError("model gone")
        return f"[{tgt}] {text}"


def search_fn(query, k=5, system=None, sourcebooks=None, content_only=False):
    book = sourcebooks[0]
    return [{"id": f"{book}-{i}", "text": query, "score": 1.0,
             "metadata": {"sourcebook": book, "page": i}} for i in range(k)]


def fanout(query, **kw):
    return retrieve.fanout_search(query, **{**kw, "search_fn": search_fn})


class Provider(llm.LLMProvider):
    model = "fake"

    def complete(self, system_prompt, user_prompt):
        return "answer. Sources: [srd51, p.0]"


def engine(translator=None, **ports):
    return RagEngine(ports=Ports(
        fanout_fn=fanout, translator=translator or Translator(),
        lang_map=dict(BOOKS), query_lang_detect_fn=lambda q: "uk", **ports))


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(retrieve, "_sourcebooks", return_value=list(BOOKS))
        p.start()
        self.addCleanup(p.stop)

    def search(self, eng, **req):
        return eng.search(SearchRequest(query=QUERY, use_intent=False, **req),
                          context=traced("req-42"))

    def test_healthy_search(self):
        d = self.search(engine()).diagnostics
        self.assertEqual(d.request_id, "req-42")
        self.assertEqual(d.degraded, [])
        self.assertEqual(d.retrieval_queries,
                         {"en": f"[en] {QUERY}", "ru": f"[ru] {QUERY}"})
        self.assertTrue({"intent", "language", "search", "translate",
                         "gate"} <= set(d.timings_ms))
        self.assertIsNone(d.prompt_version)  # search has no prompt

    def test_raw_fallback_is_reported_as_translate_degraded(self):
        d = self.search(engine(Translator(fail={"ru"}))).diagnostics
        self.assertEqual(d.degraded, ["translate"])
        self.assertEqual(d.retrieval_queries["ru"], QUERY)

    def test_failed_intent_judge_is_reported(self):
        def boom(q):
            raise TimeoutError("jev down")

        res = engine(detect_fn=boom).search(SearchRequest(query=QUERY), context=LIBRARY)
        self.assertIn("intent", res.diagnostics.degraded)

    def test_missing_judge_key_is_not_a_degradation(self):
        res = engine().search(SearchRequest(query=QUERY), context=LIBRARY)  # intent on, no key
        self.assertNotIn("intent", res.diagnostics.degraded)

    def test_degraded_gate_is_reported(self):
        partly = lambda q, hits: [{"hit": h, "route": "error"} for h in hits[:1]] + [
            {"hit": h, "route": "include"} for h in hits[1:]]
        res = self.search(engine(gate_fn=partly), use_gate=True)
        self.assertEqual(res.gate_status, "degraded")
        self.assertIn("gate", res.diagnostics.degraded)

    def test_ask_adds_prompt_generation_and_context(self):
        res = engine().ask(AskRequest(query=QUERY, use_intent=False),
                           Credentials(), provider=Provider(), context=traced("r1"))
        d = res.diagnostics
        self.assertEqual(d.request_id, "r1")
        self.assertEqual(d.prompt_version,
                         llm.prompt_version(get_adapter("dnd-5e")))
        self.assertRegex(d.prompt_version, r"^dnd-5e@1:[0-9a-f]{10}$")
        self.assertIn("generate", d.timings_ms)
        self.assertEqual((d.used_hits, d.dropped_hits), (5, 0))

    def test_stream_meta_then_done(self):
        events = list(engine().ask_stream(
            AskRequest(query=QUERY, use_intent=False), Credentials(),
            provider=Provider(), context=traced("r2")))
        meta, done = events[0].result.diagnostics, events[-1].result.diagnostics
        self.assertNotIn("generate", meta.timings_ms)
        self.assertIsNone(meta.prompt_version)
        self.assertIn("generate", done.timings_ms)
        self.assertEqual((meta.request_id, done.request_id), ("r2", "r2"))

    def test_trace_does_not_leak_out_of_a_request(self):
        self.search(engine())
        self.assertIsNone(diagnostics.current())


class TraceTest(unittest.TestCase):
    def test_no_trace_is_a_no_op(self):
        out = retrieve.query_variants(QUERY, "uk", ["en"], Translator(fail={"en"}))
        self.assertEqual(out, [QUERY])
        self.assertIsNone(diagnostics.current())

    def test_stages_add_up_and_degradations_stay_unique(self):
        t = diagnostics.Trace()
        with diagnostics.tracing(t):
            with diagnostics.stage("x"):
                pass
            with diagnostics.stage("x"):
                pass
            diagnostics.degrade("gate")
            diagnostics.degrade("gate")
        self.assertEqual(list(t.timings_ms), ["x"])
        self.assertEqual(t.degraded, ["gate"])

    def test_prompt_version_tracks_the_wording(self):
        import dataclasses

        dnd = get_adapter("dnd-5e")
        reworded = dataclasses.replace(dnd, answer_role="You are a rules lawyer.")
        self.assertNotEqual(llm.prompt_version(dnd), llm.prompt_version(reworded))


if __name__ == "__main__":
    unittest.main()
