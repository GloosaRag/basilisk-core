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


if __name__ == "__main__":
    unittest.main()
