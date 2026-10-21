"""Unit tests for the shared pipeline (ragout/pipeline.py) — no index, no API.

Parity with ask.py CLI defaults: intent -> width -> fanout_search(mode_fn)
-> gate -> answer. All external stages are faked via QueryOptions deps.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ragout import llm
from ragout.pipeline import (QueryOptions, apply_gate, resolve_intent,
                             resolve_intent_detail,
                             resolve_mode_fn, resolve_width, retrieve,
                             run_query)
from ragout.retrieve import hybrid_search, search


class StubProvider(llm.LLMProvider):
    """Captures prompts, returns canned text."""

    def __init__(self, text="canned answer"):
        self.system = None
        self.user = None
        self.text = text

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.system = system_prompt
        self.user = user_prompt
        return self.text


def make_hit(i=0, book="srd51"):
    return {"id": f"{book}-p1-{i}", "text": f"chunk {i}",
            "metadata": {"sourcebook": book, "page": 1},
            "score": 0.9 - i * 0.1, "page": 1}


def make_fanout(hits):
    """Fake fanout_search: records kwargs, returns canned hits."""
    calls = []

    def fanout(query, **kwargs):
        calls.append({"query": query, **kwargs})
        return list(hits)

    fanout.calls = calls
    return fanout


def make_detect(intent="list_all", confidence=0.9):
    def detect(query):
        return {"intent": intent, "confidence": confidence,
                "probs": {}, "model": "fake"}
    return detect


def include_all(query, hits):
    return [{"hit": h, "answers": {}, "route": "include"} for h in hits]


class ResolveWidthTest(unittest.TestCase):
    def test_default_query_retrieves_five(self):
        self.assertEqual(resolve_width("default"), (5, 5))

    def test_list_all_retrieves_fifteen(self):
        self.assertEqual(resolve_width("list_all"), (15, 15))

    def test_gate_judges_breadth_default(self):
        self.assertEqual(resolve_width("default", use_gate=True), (5, 10))

    def test_gate_judges_breadth_list(self):
        self.assertEqual(resolve_width("list_all", use_gate=True), (15, 20))

    def test_explicit_k_wins_over_intent(self):
        self.assertEqual(resolve_width("list_all", k=3), (3, 3))

    def test_explicit_gate_k_wins(self):
        self.assertEqual(resolve_width("default", use_gate=True, gate_k=7),
                         (5, 7))

    def test_gate_k_irrelevant_without_gate(self):
        self.assertEqual(resolve_width("default", gate_k=7), (5, 5))


class ResolveModeTest(unittest.TestCase):
    def test_default_is_hybrid(self):
        self.assertIs(resolve_mode_fn(), hybrid_search)

    def test_vec_flag_is_plain_search(self):
        self.assertIs(resolve_mode_fn(vec=True), search)

    def test_list_all_is_vec_only(self):
        self.assertIs(resolve_mode_fn(list_all=True), search)

    def test_per_book_wins_over_vec(self):
        from ragout.retrieve import per_book_search
        self.assertIs(resolve_mode_fn(per_book=True, vec=True),
                      per_book_search)


class ResolveIntentTest(unittest.TestCase):
    def test_no_intent_skips_detection(self):
        self.assertEqual(resolve_intent("q", use_intent=False),
                         ("default", False))

    def test_confident_list_all_routes_wide(self):
        self.assertEqual(
            resolve_intent("q", detect_fn=make_detect("list_all", 0.9)),
            ("list_all", True))

    def test_low_confidence_falls_back_to_default(self):
        self.assertEqual(
            resolve_intent("q", detect_fn=make_detect("list_all", 0.1)),
            ("default", False))

    def test_out_of_scope_does_not_change_behavior(self):
        self.assertEqual(
            resolve_intent("q", detect_fn=make_detect("out_of_scope", 0.99)),
            ("default", False))

    def test_detector_error_fails_safe(self):
        def boom(query):
            raise RuntimeError("no key")
        self.assertEqual(resolve_intent("q", detect_fn=boom),
                         ("default", False))


class ResolveIntentDetailTest(unittest.TestCase):
    def test_reports_confidence_even_without_behavior_change(self):
        self.assertEqual(
            resolve_intent_detail("q", detect_fn=make_detect("list_all", 0.1)),
            ("default", False, 0.1))

    def test_confident_list_all(self):
        self.assertEqual(
            resolve_intent_detail("q", detect_fn=make_detect("list_all", 0.9)),
            ("list_all", True, 0.9))

    def test_off_or_failed_is_none(self):
        def boom(query):
            raise RuntimeError("no key")
        self.assertEqual(resolve_intent_detail("q", use_intent=False),
                         ("default", False, None))
        self.assertEqual(resolve_intent_detail("q", detect_fn=boom),
                         ("default", False, None))


class RetrieveTest(unittest.TestCase):
    def test_debug_fields_query_lang_and_confidence(self):
        fanout = make_fanout([make_hit()])
        opts = QueryOptions(fanout_fn=fanout,
                            detect_fn=make_detect("default", 0.77),
                            query_lang_detect_fn=lambda q: "UK")
        res = retrieve("Як працює захоплення?", opts)
        self.assertEqual(res.query_lang, "uk")
        self.assertEqual(res.intent_confidence, 0.77)

    def test_query_lang_detector_failure_is_none(self):
        def boom(q):
            raise RuntimeError("detector down")
        opts = QueryOptions(use_intent=False, fanout_fn=make_fanout([]),
                            query_lang_detect_fn=boom)
        res = retrieve("q", opts)
        self.assertIsNone(res.query_lang)
        self.assertIsNone(res.intent_confidence)

    def test_default_path_is_hybrid_k5(self):
        fanout = make_fanout([make_hit()])
        opts = QueryOptions(use_intent=False, fanout_fn=fanout)
        res = retrieve("how does grapple work?", opts)
        self.assertEqual(res.k, 5)
        self.assertEqual(res.width, 5)
        self.assertFalse(res.list_all)
        self.assertIs(fanout.calls[0]["search_fn"], hybrid_search)
        self.assertEqual(fanout.calls[0]["k"], 5)
        self.assertEqual(len(res.hits), 1)
        self.assertIsNone(res.gated)

    def test_list_all_goes_wide_vec(self):
        fanout = make_fanout([make_hit()])
        opts = QueryOptions(fanout_fn=fanout,
                            detect_fn=make_detect("list_all", 0.9))
        res = retrieve("all races?", opts)
        self.assertEqual((res.k, res.width), (15, 15))
        self.assertTrue(res.list_all)
        self.assertIs(fanout.calls[0]["search_fn"], search)

    def test_filters_pass_through(self):
        fanout = make_fanout([])
        opts = QueryOptions(use_intent=False, fanout_fn=fanout,
                            system=None, sourcebooks=["srd51"],
                            content_only=True)
        retrieve("q", opts)
        call = fanout.calls[0]
        self.assertIsNone(call["system"])
        self.assertEqual(call["sourcebooks"], ["srd51"])
        self.assertTrue(call["content_only"])

    def test_gate_keeps_only_included(self):
        hits = [make_hit(0), make_hit(1)]
        gated = [{"hit": hits[0], "answers": {}, "route": "include"},
                 {"hit": hits[1], "answers": {}, "route": "exclude"}]
        fanout = make_fanout(hits)
        opts = QueryOptions(use_intent=False, fanout_fn=fanout,
                            use_gate=True,
                            gate_fn=lambda q, h: gated)
        res = retrieve("q", opts)
        self.assertEqual(res.hits, [hits[0]])
        self.assertEqual(res.gated, gated)
        self.assertEqual((res.k, res.width), (5, 10))

    def test_gate_failure_falls_back_to_ungated(self):
        hits = [make_hit()]
        fanout = make_fanout(hits)

        def boom(query, h):
            raise TimeoutError("jev down")

        opts = QueryOptions(use_intent=False, fanout_fn=fanout,
                            use_gate=True, gate_fn=boom)
        res = retrieve("q", opts)
        self.assertEqual(res.hits, hits)
        self.assertIsNone(res.gated)


class RunQueryTest(unittest.TestCase):
    def test_answer_returned_with_hits(self):
        provider = StubProvider()
        fanout = make_fanout([make_hit()])
        opts = QueryOptions(use_intent=False, fanout_fn=fanout)
        res = run_query("grapple?", provider, opts)
        self.assertEqual(res.answer, "canned answer")
        self.assertEqual(len(res.hits), 1)
        self.assertEqual(res.intent, "default")
        self.assertIn("grapple?", provider.user)

    def test_list_all_prompt_reaches_provider(self):
        provider = StubProvider()
        fanout = make_fanout([make_hit()])
        opts = QueryOptions(fanout_fn=fanout,
                            detect_fn=make_detect("list_all", 0.9))
        res = run_query("all spells?", provider, opts)
        self.assertTrue(res.list_all)
        self.assertIn("total count", provider.user.lower())

    def test_answer_error_propagates(self):
        class DeadProvider(llm.LLMProvider):
            def complete(self, system_prompt, user_prompt):
                raise RuntimeError("no key")

        fanout = make_fanout([make_hit()])
        opts = QueryOptions(use_intent=False, fanout_fn=fanout)
        with self.assertRaises(RuntimeError):
            run_query("q", DeadProvider(), opts)


class ApplyGateTest(unittest.TestCase):
    def test_gate_off_returns_hits_untouched(self):
        hits = [make_hit()]
        out, gated = apply_gate("q", hits, use_gate=False)
        self.assertEqual(out, hits)
        self.assertIsNone(gated)


if __name__ == "__main__":
    unittest.main()
