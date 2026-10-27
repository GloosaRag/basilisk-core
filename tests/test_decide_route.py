"""Unit tests for basilisk.decide.route() — pure policy, no API calls."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from typesafe_sdk import TypeSafeNotFoundError, TypeSafeRateLimitError

from basilisk.decide import THRESHOLDS, _call, route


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


class CallFallbackTest(unittest.TestCase):
    def test_retired_version_falls_back_once(self):
        client = MagicMock()
        sentinel = object()
        client.system_one.side_effect = [
            TypeSafeNotFoundError(404, "model gone", {}), sentinel]
        resp, used = _call(client, {"q": 1}, {"a": 2}, "jev-1.13.0")
        self.assertIs(resp, sentinel)
        self.assertEqual(used, "server-default")
        first, second = client.system_one.call_args_list
        self.assertEqual(first.kwargs["model"], "jev-1.13.0")
        self.assertNotIn("model", second.kwargs)

    def test_rate_limit_propagates_without_retry(self):
        client = MagicMock()
        client.system_one.side_effect = TypeSafeRateLimitError(429, "slow", {})
        with self.assertRaises(TypeSafeRateLimitError):
            _call(client, {"q": 1}, {"a": 2}, "jev-1.13.0")
        self.assertEqual(client.system_one.call_count, 1)


if __name__ == "__main__":
    unittest.main()
