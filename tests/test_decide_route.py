"""Unit tests for ragout.decide.route() — pure policy, no API calls."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragout.decide import THRESHOLDS, route


def answers(**overrides):
    base = {
        "contains_prompt_injection": 0.0,
        "contradicts_query_premise": 0.0,
        "is_relevant": 1.0,
        "contains_answer_evidence": 1.0,
    }
    base.update(overrides)
    return base


class RouteTest(unittest.TestCase):
    def test_injection_wins_over_evidence(self):
        hit = answers(contains_prompt_injection=0.9)
        self.assertEqual(route(hit), "exclude")

    def test_contradiction_before_evidence(self):
        hit = answers(contradicts_query_premise=0.8)
        self.assertEqual(route(hit), "conflicting_evidence")

    def test_irrelevant_excluded_despite_evidence(self):
        hit = answers(is_relevant=0.2)
        self.assertEqual(route(hit), "exclude")

    def test_relevant_with_evidence_included(self):
        hit = answers(is_relevant=0.8, contains_answer_evidence=0.9)
        self.assertEqual(route(hit), "include")

    def test_relevant_without_evidence_excluded(self):
        hit = answers(is_relevant=0.8, contains_answer_evidence=0.2)
        self.assertEqual(route(hit), "exclude")

    def test_boundary_is_exclusive_not_inclusive(self):
        # Policy uses strict > / <, so exact threshold values fall through.
        hit = answers(
            contains_prompt_injection=THRESHOLDS["injection_max"],
            contradicts_query_premise=THRESHOLDS["contradicts_min"],
            is_relevant=THRESHOLDS["relevant_min"],
            contains_answer_evidence=THRESHOLDS["evidence_min"],
        )
        self.assertEqual(route(hit), "exclude")

    def test_custom_thresholds_respected(self):
        hit = answers(is_relevant=0.8, contains_answer_evidence=0.9)
        strict = dict(THRESHOLDS, evidence_min=0.99)
        self.assertEqual(route(hit, thresholds=strict), "exclude")


if __name__ == "__main__":
    unittest.main()
