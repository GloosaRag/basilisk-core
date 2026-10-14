"""Unit tests for scripts/eval_lang_gap.py pure core — all mocked.

No index, no encoder, no network: hits are hand-built dicts and the
retrieval fn is a stub. Covers positive (success) + negative
(failure/edge) cases for every behavior.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_lang_gap as gap


def make_hit(text, book="handbook2024ru", page=105, score=0.88):
    return {"text": text,
            "metadata": {"sourcebook": book, "page": page},
            "score": score, "page": page}


class NeedleRanksTest(unittest.TestCase):
    def test_finds_needle_ranks_case_insensitively(self):
        # Arrange: hits where the needle appears in hit #1, lowercase.
        hits = [make_hit("про жреца вообще"), make_hit("ДОМЕН ВОЙНЫ тут")]
        # Act.
        ranks = gap.needle_ranks(hits, ("Домен войны",))
        # Assert: rank recorded (positive case).
        self.assertEqual(ranks, {"Домен войны": 1})

    def test_absent_needle_is_none(self):
        # Arrange: hits without the needle.
        hits = [make_hit("про жреца вообще")]
        # Act.
        ranks = gap.needle_ranks(hits, ("Домен войны",))
        # Assert: miss recorded, not crash (negative case).
        self.assertEqual(ranks, {"Домен войны": None})


class RecallScoreTest(unittest.TestCase):
    def test_full_recall_is_one(self):
        # Arrange/Act/Assert: all found -> 1.0 (positive case).
        self.assertEqual(gap.recall_score({"a": 0, "b": 2}), 1.0)

    def test_partial_and_empty(self):
        # Arrange/Act/Assert: half found -> 0.5; empty -> 0.0 (negative).
        self.assertEqual(gap.recall_score({"a": 0, "b": None}), 0.5)
        self.assertEqual(gap.recall_score({}), 0.0)


class SummarizeRunTest(unittest.TestCase):
    def test_counts_books_and_recall(self):
        # Arrange: two books, one needle hit.
        hits = [make_hit("Домен войны", book="handbook2024ru", page=105),
                make_hit("other", book="srd51", page=7)]
        # Act.
        summary = gap.summarize_run("q", "RU", "vec", hits)
        # Assert (positive case).
        self.assertEqual(summary["recall"], 0.25)
        self.assertEqual(summary["books"],
                         {"handbook2024ru": 1, "srd51": 1})
        self.assertEqual(summary["pages"], [105, 7])

    def test_empty_hits_scores_zero(self):
        # Arrange/Act: no hits (negative case).
        summary = gap.summarize_run("q", "UA", "vec", [])
        # Assert: zero recall, None top score, no crash.
        self.assertEqual(summary["recall"], 0.0)
        self.assertIsNone(summary["top_score"])


class GapSummaryTest(unittest.TestCase):
    def test_delta_flags_degradation(self):
        # Arrange: RU 1.0, UA 0.0.
        ru = {"mode": "vec", "recall": 1.0}
        ua = {"mode": "vec", "recall": 0.0}
        # Act.
        result = gap.gap_summary(ru, ua)
        # Assert (positive case).
        self.assertEqual(result["delta"], 1.0)
        self.assertTrue(result["degraded"])

    def test_no_gap_when_equal(self):
        # Arrange/Act: equal recall (negative case — no degradation).
        result = gap.gap_summary({"mode": "hyb", "recall": 0.5},
                                 {"mode": "hyb", "recall": 0.5})
        # Assert.
        self.assertEqual(result["delta"], 0.0)
        self.assertFalse(result["degraded"])


class RunCaseTest(unittest.TestCase):
    def test_retrieval_error_becomes_summary(self):
        # Arrange: search fn that explodes (negative case).
        bad_fn = MagicMock(side_effect=RuntimeError("index down"))
        # Act.
        summary = gap.run_case("q", "RU", "vec", bad_fn)
        # Assert: error captured, recall 0, no raise.
        self.assertEqual(summary["recall"], 0.0)
        self.assertIn("RuntimeError", summary["error"])

    def test_format_report_marks_degraded(self):
        # Arrange: full RU recall, zero UA recall.
        ru = gap.summarize_run("rq", "RU", "vec",
                               [make_hit("Домен войны Домен жизни "
                                         "Домен света Домен обмана")])
        ua = gap.summarize_run("uq", "UA", "vec",
                               [make_hit("щось про жерця")])
        # Act.
        report = gap.format_report([ru, ua], [gap.gap_summary(ru, ua)])
        # Assert (positive case): numbers + observation present.
        self.assertIn("4/4", report)
        self.assertIn("0/4", report)
        self.assertIn("UA DEGRADED", report)


if __name__ == "__main__":
    unittest.main()
