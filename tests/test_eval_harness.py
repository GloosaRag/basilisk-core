"""Unit tests for evals/run.py helpers — check_entry() + compare() are pure."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_PY = ROOT / "evals" / "run.py"

_spec = importlib.util.spec_from_file_location("eval_run", RUN_PY)
eval_run = importlib.util.module_from_spec(_spec)
sys.modules["eval_run"] = eval_run
_spec.loader.exec_module(eval_run)


def hit(text, sourcebook="srd51", page_type="Content"):
    return {"text": text,
            "metadata": {"sourcebook": sourcebook, "page_type": page_type}}


class CheckEntryTest(unittest.TestCase):
    def test_all_needles_found_is_pass(self):
        entry = {"needles": ["grapple", "athletics"]}
        verdict, metrics = eval_run.check_entry(
            entry, [hit("Grapple uses Athletics check")])
        self.assertEqual(verdict, "PASS")
        self.assertTrue(metrics["hit"])

    def test_missing_needle_is_fail(self):
        entry = {"needles": ["grapple", "fireball"]}
        verdict, _ = eval_run.check_entry(entry, [hit("grapple only")])
        self.assertEqual(verdict, "FAIL")

    def test_min_recall_gate_for_lists(self):
        entry = {"needles": ["a", "b", "c"], "min_recall": 2}
        verdict, metrics = eval_run.check_entry(
            entry, [hit("has a here"), hit("has b here")])
        self.assertEqual(verdict, "PASS")
        self.assertTrue(metrics["min_recall_ok"])

    def test_min_recall_replaces_full_hit(self):
        # 2/3 found: 'hit' is False, but the list verdict follows recall.
        entry = {"needles": ["a", "b", "c"], "min_recall": 2}
        _, metrics = eval_run.check_entry(
            entry, [hit("has a here"), hit("has b here")])
        self.assertFalse(metrics["hit"])
        self.assertTrue(metrics["min_recall_ok"])

    def test_below_min_recall_is_fail(self):
        entry = {"needles": ["a", "b", "c"], "min_recall": 2}
        verdict, metrics = eval_run.check_entry(entry, [hit("has a here")])
        self.assertEqual(verdict, "FAIL")
        self.assertFalse(metrics["min_recall_ok"])

    def test_cross_book_sources_required(self):
        entry = {"needles": ["rule"], "need_sources": ["srd51", "ru"]}
        verdict, metrics = eval_run.check_entry(
            entry, [hit("rule one", "srd51"), hit("rule two", "ru")])
        self.assertEqual(verdict, "PASS")
        self.assertTrue(metrics["sources_ok"])

    def test_garbage_entries_always_pass(self):
        verdict, _ = eval_run.check_entry({"type": "garbage"}, [])
        self.assertEqual(verdict, "PASS")

    def test_answer_level_entries_skip(self):
        verdict, _ = eval_run.check_entry(
            {"expected_behavior": "abstain"}, [])
        self.assertEqual(verdict, "SKIP")


class CompareTest(unittest.TestCase):
    def test_identical_metrics_is_same(self):
        old = {"hit": True, "recall": 1.0, "junk": 0}
        self.assertEqual(eval_run.compare(old, dict(old)), "SAME")

    def test_recall_gain_is_better(self):
        self.assertEqual(
            eval_run.compare({"recall": 0.5}, {"recall": 1.0}), "BETTER")

    def test_hit_loss_is_regression(self):
        self.assertEqual(
            eval_run.compare({"hit": True}, {"hit": False}), "REGRESSION")

    def test_junk_growth_is_regression(self):
        self.assertEqual(
            eval_run.compare({"junk": 0}, {"junk": 2}), "REGRESSION")



class GateExitCodeTest(unittest.TestCase):
    """evals/run.py is a CI gate (TZ C11.1): REGRESSION or ERROR -> exit 1.

    Retrieval is faked; dataset and baseline are temp files.
    """

    def run_main(self, entries, baseline, fake_search, extra=(),
                 manifest=None):
        import json
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "golden.json"
            bl = Path(tmp) / "baseline.json"
            ds.write_text(json.dumps(entries), encoding="utf-8")
            bl.write_text(json.dumps(baseline), encoding="utf-8")
            fp = (lambda path: (manifest or ("fp-now", {"books": ["b"]})))
            with patch.object(eval_run, "DATASET", ds), \
                    patch.object(eval_run, "BASELINE", bl), \
                    patch.object(eval_run, "index_fingerprint", fp), \
                    patch("basilisk.settings.configure", lambda s: None), \
                    patch("basilisk.retrieve.hybrid_search", fake_search), \
                    patch.object(sys, "argv", ["run.py", "--quiet",
                                               "--mode", "hyb", *extra]):
                try:
                    eval_run.main()
                    return 0
                except SystemExit as e:
                    return e.code

    ENTRIES = [{"query": "q1", "system": "dnd-5e", "needles": ["x"]},
               {"query": "q2", "system": "dnd-5e", "needles": ["y"]}]

    def baseline(self, hit_q1=True, fingerprint=None, key="q1"):
        m = {"hit": hit_q1, "recall": 1.0 if hit_q1 else 0.0,
             "first_rank": 0 if hit_q1 else None, "junk": 0}
        combo = {"mode": "hyb", "scope": "scoped", "entries": {key: m}}
        if fingerprint:
            combo["fingerprint"] = fingerprint
        return {"combos": {"hyb/scoped": combo}}

    def test_same_as_baseline_exits_zero(self):
        code = self.run_main(self.ENTRIES, self.baseline(),
                             lambda q, **kw: [hit("x y")])
        self.assertEqual(code, 0)

    def test_regression_exits_one(self):
        code = self.run_main(self.ENTRIES, self.baseline(),
                             lambda q, **kw: [hit("nothing")])
        self.assertEqual(code, 1)

    def test_error_entry_is_recorded_and_exits_one(self):
        def flaky(q, **kw):
            if q == "q2":
                raise RuntimeError("index gone")
            return [hit("x")]

        code = self.run_main(self.ENTRIES, self.baseline(), flaky)
        self.assertEqual(code, 1)


    def test_baseline_from_other_index_is_not_compared(self):
        code = self.run_main(self.ENTRIES, self.baseline(fingerprint="old"),
                             lambda q, **kw: [hit("nothing")])
        self.assertEqual(code, 2)

    def test_compare_anyway_overrides_fingerprint_guard(self):
        code = self.run_main(self.ENTRIES, self.baseline(fingerprint="old"),
                             lambda q, **kw: [hit("x y")],
                             extra=["--compare-anyway"])
        self.assertEqual(code, 0)

    def test_entries_keyed_by_stable_id(self):
        entries = [dict(self.ENTRIES[0], id="g001", query="renamed q1")]
        code = self.run_main(entries,
                             self.baseline(fingerprint="fp-now", key="g001"),
                             lambda q, **kw: [hit("nothing")])
        self.assertEqual(code, 1)  # compared by id despite the new text


class IndexFingerprintTest(unittest.TestCase):
    def test_same_books_model_count_same_hash_regardless_of_paths(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            a.write_text(json.dumps({"books": ["/x/srd51.jsonl"],
                                     "model": "m", "count": 3}))
            b.write_text(json.dumps({"books": ["data/processed/srd51.jsonl"],
                                     "model": "m", "count": 3}))
            self.assertEqual(eval_run.index_fingerprint(a)[0],
                             eval_run.index_fingerprint(b)[0])
            b.write_text(json.dumps({"books": ["srd51.jsonl", "ru.jsonl"],
                                     "model": "m", "count": 9}))
            self.assertNotEqual(eval_run.index_fingerprint(a)[0],
                                eval_run.index_fingerprint(b)[0])

    def test_missing_manifest(self):
        self.assertIsNone(eval_run.index_fingerprint("/nonexistent")[0])


class PipelineHitsTest(unittest.TestCase):
    def test_oracle_intent_drives_width_without_jev(self):
        from unittest.mock import patch
        seen = {}

        def fake_fanout(query, **kw):
            seen[query] = kw["k"]
            return []

        with patch("basilisk.pipeline.fanout_search", fake_fanout):
            eval_run.pipeline_hits({"query": "list q", "type": "list",
                                    "system": "dnd-5e"}, None)
            eval_run.pipeline_hits({"query": "fact q", "type": "factual",
                                    "system": "dnd-5e"}, None)
        self.assertEqual(seen, {"list q": 15, "fact q": 5})


if __name__ == "__main__":
    unittest.main()
