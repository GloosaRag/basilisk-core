"""L2 judge calibration (P03.M04.S01.T03): pure agreement helpers."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "judge_calibration", ROOT / "evals" / "judge_calibration.py")
cal = importlib.util.module_from_spec(_spec)
sys.modules["judge_calibration"] = cal
_spec.loader.exec_module(cal)


def row(label, predicted):
    return {"label": label, "predicted": predicted}


class StatusMapTest(unittest.TestCase):
    def test_status_mapping(self):
        self.assertEqual(cal.map_status("supported"), "supported")
        self.assertEqual(cal.map_status("contradicted"), "unsupported")
        self.assertEqual(cal.map_status("insufficient"), "ambiguous")
        self.assertEqual(cal.map_status("unavailable"), "error")

    def test_multi_sentence_claim_is_fail_closed(self):
        self.assertEqual(cal.combine(["supported", "supported"]), "supported")
        self.assertEqual(cal.combine(["supported", "contradicted"]),
                         "unsupported")
        self.assertEqual(cal.combine(["supported", "insufficient"]),
                         "ambiguous")
        self.assertEqual(cal.combine(["supported", "unavailable"]), "error")
        self.assertEqual(cal.combine([]), "error")


class AgreementTest(unittest.TestCase):
    def test_agreement_confusion_and_kappa(self):
        rows = [row("supported", "supported"),
                row("supported", "ambiguous"),
                row("unsupported", "unsupported"),
                row("ambiguous", "ambiguous")]
        self.assertEqual(cal.agreement(rows), 0.75)
        table = cal.confusion(rows)
        self.assertEqual(table["supported"]["supported"], 1)
        self.assertEqual(table["supported"]["ambiguous"], 1)
        self.assertEqual(cal.per_class(rows)["supported"],
                         {"n": 2, "precision": 1.0, "recall": 0.5})
        self.assertEqual(cal.kappa(rows), 0.636)

    def test_errors_are_not_agreement(self):
        rows = [row("supported", "error")]
        self.assertIsNone(cal.agreement(rows))
        self.assertIsNone(cal.kappa(rows))
        self.assertEqual(cal.confusion(rows)["supported"]["error"], 1)


class DecisionTest(unittest.TestCase):
    REVIEWED = {"status": "reviewed", "human_reviewed": True}
    COUNTS = {"supported": 20, "unsupported": 15, "ambiguous": 15}
    RECALLS = {"supported": 0.9, "unsupported": 0.7, "ambiguous": 0.7}

    def decide(self, labels=None, agreement=0.9, coverage=1.0, n=50,
               counts=None, kappa=0.7, recalls=None):
        return cal.decide(labels or self.REVIEWED, agreement, coverage,
                          n, counts or self.COUNTS, kappa,
                          recalls or self.RECALLS)

    def test_adequate_reviewed_sample_can_enable(self):
        self.assertTrue(self.decide())

    def test_small_sample_can_pass_only_if_it_beats_majority_by_margin(self):
        counts = {"supported": 21, "unsupported": 3, "ambiguous": 3}
        self.assertTrue(self.decide(n=27, counts=counts,
                                    agreement=0.9))
        self.assertFalse(self.decide(n=27, counts=counts,
                                     agreement=0.85))

    def test_guard_rejects_draft_coverage_agreement_kappa_and_recall(self):
        self.assertFalse(self.decide({"status": "draft",
                                      "human_reviewed": True}))
        self.assertFalse(self.decide({"status": "reviewed",
                                      "human_reviewed": "true"}))
        self.assertFalse(self.decide(coverage=0.99))
        self.assertFalse(self.decide(agreement=0.84))
        self.assertFalse(self.decide(kappa=0.5))
        self.assertFalse(self.decide(recalls={"supported": 0.9,
                                              "unsupported": 0.4,
                                              "ambiguous": 0.6}))
        self.assertFalse(self.decide(recalls={"supported": 0.9,
                                              "unsupported": 0.7,
                                              "ambiguous": 0.4}))
        self.assertFalse(self.decide(recalls={"supported": 0.5,
                                              "unsupported": 0.7,
                                              "ambiguous": 0.7}))


class LabelValidationTest(unittest.TestCase):
    def label(self, **overrides):
        import hashlib
        import json
        claim = "Claim one."
        base = {
            "id": "L1", "entry_id": "g1", "segment_index": 0,
            "claim": claim,
            "claim_sha256": hashlib.sha256(claim.encode()).hexdigest(),
            "entry_prompt_sha256": "k",
            "used_sha256": hashlib.sha256(json.dumps(
                [("c1", "Claim one.")], ensure_ascii=False).encode()).hexdigest(),
            "label": "supported",
        }
        base.update(overrides)
        return base

    def fixtures(self):
        labels = {"labels": [self.label()]}
        baseline = {"entries": {"g1": {"source": "provider",
                                       "answer": "Claim one. Claim two.",
                                       "prompt_sha256": "k", "used_ids": ["c1"]}}}
        passages = {"c1": {"id": "c1", "text": "Claim one."}}
        return labels, baseline, passages

    def test_changed_claim_is_rejected(self):
        labels, baseline, passages = self.fixtures()
        labels["labels"][0]["claim_sha256"] = "bad"
        with self.assertRaises(ValueError):
            cal.load_rows(labels, baseline, passages)

    def test_duplicate_and_wrong_segment_are_rejected(self):
        labels, baseline, passages = self.fixtures()
        labels["labels"].append(dict(labels["labels"][0]))
        with self.assertRaises(ValueError):
            cal.load_rows(labels, baseline, passages)
        labels, baseline, passages = self.fixtures()
        labels["labels"][0]["claim"] = "Claim two."
        labels["labels"][0]["claim_sha256"] = __import__("hashlib").sha256(
            b"Claim two.").hexdigest()
        with self.assertRaises(ValueError):
            cal.load_rows(labels, baseline, passages)

    def test_display_path_is_repo_relative_or_absolute(self):
        self.assertEqual(cal._display_path(str(ROOT / "evals" / "x.json")),
                         "evals/x.json")
        self.assertEqual(cal._display_path("/tmp/x.json"),
                         str(Path("/tmp/x.json").resolve()))

    def test_segment_and_evidence_binding_are_enforced(self):
        labels, baseline, passages = self.fixtures()
        self.assertEqual(len(cal.load_rows(labels, baseline, passages)), 1)
        for key, value in (("segment_index", 9), ("entry_prompt_sha256", "other"),
                           ("used_sha256", "bad"), ("label", "made-up")):
            broken = self.fixtures()
            broken[0]["labels"][0][key] = value
            with self.assertRaises(ValueError):
                cal.load_rows(*broken)


if __name__ == "__main__":
    unittest.main()
