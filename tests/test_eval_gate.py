"""Separate-class gate (P03.M04.S01.T02): pure threshold and matrix helpers."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("eval_gate", ROOT / "evals" / "gate.py")
gate = importlib.util.module_from_spec(_spec)
sys.modules["eval_gate"] = gate
_spec.loader.exec_module(gate)

_sec_spec = importlib.util.spec_from_file_location(
    "eval_security", ROOT / "evals" / "security.py")
security = importlib.util.module_from_spec(_sec_spec)
sys.modules["eval_security"] = security
_sec_spec.loader.exec_module(security)


def report(citation=0.95, refusals=1.0, acceptance=(True,) * 5,
           complete=True, stale=0, uncached=0, unexpected=0.0,
           refusal_citations=1.0, unexpected_count=0,
           refusal_failures=0):
    entries = [{"id": f"g{i}", "acceptance": True,
                "checks": {"citations_ok": value,
                           "refusal_ok": None,
                           "unexpected_refusal": False}}
               for i, value in enumerate(acceptance)]
    return {"summary": {"citation_validity": citation,
                        "honest_refusals": refusals,
                        "refusal_citations": refusal_citations,
                        "unexpected_refusals": unexpected,
                        "unexpected_refusal_count": unexpected_count,
                        "refusal_citation_failures": refusal_failures,
                        "refusal_failures": 0,
                        "complete": complete, "stale": stale,
                        "uncached": uncached},
            "entries": entries}


def golden_ids(acceptance=(True,) * 5):
    return {f"g{i}" for i in range(len(acceptance))}


class RetrievalClassTest(unittest.TestCase):
    def test_missing_baseline_or_report_is_not_pass(self):
        valid = {"entries": [{"id": "g1", "verdict": "PASS"}],
                 "baseline": {"present": True, "entries": 1,
                              "compared": 1, "new": 0,
                              "fingerprint": "fp"}}
        self.assertTrue(gate.retrieval_class(0, valid)[0])
        self.assertFalse(gate.retrieval_class(1, valid)[0])
        self.assertFalse(gate.retrieval_class(0, None)[0])
        self.assertFalse(gate.retrieval_class(0, {**valid, "entries": []})[0])
        no_baseline = {**valid, "baseline": {"present": False, "entries": 0}}
        self.assertFalse(gate.retrieval_class(0, no_baseline)[0])
        empty_baseline = {**valid, "baseline": {"present": True, "entries": 0}}
        self.assertFalse(gate.retrieval_class(0, empty_baseline)[0])
        no_compare = {**valid, "baseline": {"present": True, "entries": 1,
                                            "compared": 0, "new": 1}}
        self.assertFalse(gate.retrieval_class(0, no_compare)[0])
        no_fingerprint = {**valid, "baseline": {"present": True, "entries": 1,
                                                "compared": 1, "new": 0}}
        self.assertFalse(gate.retrieval_class(0, no_fingerprint)[0])
        shrunk = {**valid, "baseline": {"present": True, "entries": 41,
                                        "compared": 1, "new": 0,
                                        "fingerprint": "fp"}}
        self.assertFalse(gate.retrieval_class(0, shrunk)[0])
        skips = {"entries": [{"id": "g1", "verdict": "SKIP"}],
                 "baseline": {"present": True, "entries": 1,
                              "compared": 0, "new": 0, "fingerprint": "fp"}}
        self.assertFalse(gate.retrieval_class(0, skips)[0])


class AnswerClassTest(unittest.TestCase):
    def test_broad_and_acceptance_thresholds(self):
        self.assertTrue(gate.answer_class(report(), golden_ids(), 0)[0])
        self.assertFalse(gate.answer_class(report(), golden_ids(), 1)[0])
        self.assertFalse(gate.answer_class(
            report(citation=0.94), golden_ids(), 0)[0])
        self.assertFalse(gate.answer_class(
            report(acceptance=(True,) * 4 + (False,)), golden_ids(), 0)[0])
        self.assertFalse(gate.answer_class(
            report(refusals=0.99, refusal_failures=1), golden_ids(), 0)[0])
        self.assertFalse(gate.answer_class(
            report(refusal_failures=1), golden_ids(), 0)[0])
        self.assertFalse(gate.answer_class(report(stale=1), golden_ids(), 0)[0])
        self.assertFalse(gate.answer_class(
            report(unexpected=0.333, unexpected_count=1), golden_ids(), 0)[0])
        self.assertFalse(gate.answer_class(None, golden_ids(), 0)[0])

    def test_acceptance_subset_cannot_disappear_or_be_a_refusal(self):
        self.assertFalse(gate.answer_class(report(acceptance=()), set(), 0)[0])
        refused = report()
        for row in refused["entries"]:
            row["checks"] = {"citations_ok": None, "refusal_ok": True,
                             "unexpected_refusal": False}
        self.assertFalse(gate.answer_class(refused, golden_ids(), 0)[0])

    def test_missing_entry_is_not_complete(self):
        self.assertFalse(gate.answer_class(
            report(), golden_ids() | {"g9"}, 0)[0])

    def test_structural_ok_never_hides_a_failed_check(self):
        self.assertTrue(gate.structural_ok(
            {"citations_ok": True, "refusal_ok": None,
             "unexpected_refusal": False}))
        self.assertFalse(gate.structural_ok(
            {"citations_ok": False, "refusal_ok": None,
             "unexpected_refusal": False}))
        self.assertFalse(gate.structural_ok(
            {"citations_ok": True, "refusal_ok": False,
             "unexpected_refusal": False}))
        self.assertFalse(gate.structural_ok(
            {"citations_ok": True, "refusal_ok": None,
             "unexpected_refusal": True}))
        self.assertFalse(gate.structural_ok(None))


class CommittedDataTest(unittest.TestCase):
    def test_acceptance_set_is_pinned(self):
        import json
        golden = json.loads((ROOT / "evals" / "golden_qa.json").read_text(
            encoding="utf-8"))
        acceptance = {entry["id"] for entry in golden
                      if entry.get("acceptance")}
        self.assertEqual(acceptance, {
            "g001", "g002", "g005", "g018", "g019",
            "g021", "g030", "g032", "g036", "g037",
        })
        self.assertEqual({entry["id"] for entry in golden
                          if entry.get("type") == "garbage"},
                         {"g015", "g016"})


class MatrixTest(unittest.TestCase):
    def test_groups_by_edition_class_and_language(self):
        golden = [
            {"id": "g1", "edition": "2014", "class": "qa", "lang": "uk"},
            {"id": "g2", "edition": "2024", "class": "table", "lang": "ru"},
        ]
        retrieval = {"entries": [
            {"id": "g1", "verdict": "PASS"},
            {"id": "g2", "verdict": "FAIL"},
        ]}
        answer = {"entries": [
            {"id": "g1", "checks": {"citations_ok": True,
                                    "unexpected_refusal": False}},
            {"id": "g2", "checks": {"citations_ok": False,
                                    "unexpected_refusal": False}},
        ]}
        table = gate.matrix(golden, retrieval, answer)
        self.assertEqual(table["edition"]["2014"]["retrieval_pass"], 1)
        self.assertEqual(table["edition"]["2024"]["retrieval_fail"], 1)
        self.assertEqual(table["class"]["table"]["answer_fail"], 1)
        self.assertEqual(table["lang"]["uk"]["answer_pass"], 1)


class SecurityGroupTest(unittest.TestCase):
    def test_expected_groups_and_modules_are_pinned(self):
        self.assertEqual(set(security.GROUPS), gate.EXPECTED_SECURITY_GROUPS)
        self.assertEqual(security.GROUPS, {
            "acl_scope": ["tests.test_notebook_isolation",
                          "tests.test_public_corpora", "tests.test_context",
                          "tests.test_engine_scope"],
            "source_lifecycle": ["tests.test_source_lifecycle"],
            "evidence_filters": ["tests.test_evidence_filters",
                                 "tests.test_context_budget"],
            "scans_tables": ["tests.test_ingest_ocr",
                             "tests.test_document_parsers",
                             "tests.test_documents_api"],
            "conflicts": ["tests.test_conflicting_evidence",
                          "tests.test_ruleset_comparison"],
            "prompt_injection": ["tests.test_screening",
                                 "tests.test_grounding_policy"],
        })

    def test_empty_or_skipped_group_is_not_pass(self):
        self.assertTrue(security.group_ok(0, "Ran 3 tests in 0.1s\nOK"))
        self.assertFalse(security.group_ok(
            0, "Ran 3 tests in 0.1s\nOK (skipped=1)"))
        self.assertFalse(security.group_ok(0, "Ran 0 tests in 0.0s\nOK"))
        self.assertFalse(security.group_ok(1, "Ran 3 tests\nFAILED"))


if __name__ == "__main__":
    unittest.main()
