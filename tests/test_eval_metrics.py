"""Eval harness metrics, slices and datasets (TZ C11.6, audit CORE-50/52/53).

Report-only rank metrics (MRR, nDCG@k), retrieval-level negatives
(`absent`), per-slice tables by type and language, --dataset per adapter.
Pure helpers of evals/run.py; no index.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("eval_run_metrics",
                                               ROOT / "evals" / "run.py")
eval_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_run)


def hit(text, source="srd51", page=1, hid=None):
    return {"id": hid, "text": text,
            "metadata": {"sourcebook": source, "page": page,
                         "page_type": "Content"}}


class RankMetricsTest(unittest.TestCase):
    def test_reciprocal_rank_and_ndcg(self):
        entry = {"needles": ["grapple"]}
        hits = [hit("shove"), hit("grapple rules"), hit("fly")]
        m = eval_run.rank_metrics(entry, hits, k=3)
        self.assertEqual(m["rr"], 0.5)
        self.assertAlmostEqual(m["ndcg"], round(1 / 1.585, 4), places=3)

    def test_gold_pages_and_ids_count_as_relevant(self):
        entry = {"gold_pages": [["srd51", 94]], "gold_ids": ["c7"]}
        self.assertTrue(eval_run.relevant(entry, hit("x", page=94)))
        self.assertTrue(eval_run.relevant(entry, hit("x", page=1, hid="c7")))
        self.assertFalse(eval_run.relevant(entry, hit("x", page=95)))

    def test_nothing_relevant_scores_zero(self):
        m = eval_run.rank_metrics({"needles": ["dragon"]}, [hit("shove")], k=5)
        self.assertEqual(m, {"rr": 0.0, "ndcg": 0.0})

    def test_rank_metrics_never_move_a_baseline_verdict(self):
        old = {"hit": True, "recall": 1.0, "rr": 1.0, "ndcg": 1.0}
        new = {"hit": True, "recall": 1.0, "rr": 0.2, "ndcg": 0.3}
        self.assertEqual(eval_run.compare(old, new), "SAME")


class AbsentTest(unittest.TestCase):
    ENTRY = {"type": "negative", "expected_behavior": "abstain",
             "needles": ["Not found"], "absent": ["blood hunter"]}

    def test_absent_terms_pass_when_nothing_leaks(self):
        verdict, m = eval_run.check_entry(self.ENTRY, [hit("Barbarian rage")])
        self.assertEqual((verdict, m), ("PASS", {"absent_ok": True}))

    def test_a_leaked_term_fails(self):
        verdict, _ = eval_run.check_entry(self.ENTRY, [hit("The Blood Hunter")])
        self.assertEqual(verdict, "FAIL")

    def test_negatives_without_absent_stay_answer_level(self):
        entry = dict(self.ENTRY)
        del entry["absent"]
        self.assertEqual(eval_run.check_entry(entry, [hit("x")])[0], "SKIP")

    def test_golden_negatives_carry_absent_terms(self):
        data = json.loads((ROOT / "evals" / "golden_qa.json").read_text("utf-8"))
        with_absent = {e["id"] for e in data if "absent" in e}
        self.assertEqual(with_absent, {"g006", "g022", "g040", "g041"})


class SliceTest(unittest.TestCase):
    def test_slices_by_type_and_language(self):
        rows = [({"type": "factual", "lang": "uk"}, "PASS", {"rr": 1.0, "ndcg": 1.0,
                                                             "recall": 1.0}, 10),
                ({"type": "factual", "lang": "ru"}, "FAIL", {"rr": 0.0, "ndcg": 0.0,
                                                             "recall": 0.0}, 30),
                ({"type": "negative", "lang": "uk"}, "SKIP", {}, 5)]
        table = eval_run.slice_table(rows)
        self.assertEqual(table["all"]["n"], 2)  # SKIP is not decided
        self.assertEqual((table["lang:uk"]["pass"], table["lang:ru"]["pass"]), (1, 0))
        self.assertEqual(table["type:factual"]["mrr"], 0.5)
        self.assertEqual(table["type:factual"]["p50_ms"], 20)
        self.assertIn("lang:ru", eval_run.format_slices(table))

    def test_report_files(self):
        rows = [({"id": "g1", "type": "factual", "lang": "en"}, "PASS",
                 {"rr": 1.0, "ndcg": 1.0, "recall": 1.0}, 12.0)]
        table = eval_run.slice_table(rows)
        with tempfile.TemporaryDirectory() as tmp:
            md, js = Path(tmp) / "r.md", Path(tmp) / "r.json"
            eval_run.write_report(md, "pipeline/scoped", rows, table)
            eval_run.write_report(js, "pipeline/scoped", rows, table)
            self.assertIn("| g1 | factual | en | PASS |", md.read_text("utf-8"))
            self.assertEqual(json.loads(js.read_text("utf-8"))["entries"][0]["id"], "g1")


class DatasetTest(unittest.TestCase):
    def test_default_and_adapter_names(self):
        self.assertEqual(eval_run.resolve_dataset(None), eval_run.DATASET)
        self.assertEqual(eval_run.resolve_dataset("dnd-5e"), eval_run.DATASET)

    def test_explicit_path(self):
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            self.assertEqual(eval_run.resolve_dataset(f.name), Path(f.name))

    def test_unknown_dataset_exits(self):
        with self.assertRaises(SystemExit):
            eval_run.resolve_dataset("no-such-adapter")


if __name__ == "__main__":
    unittest.main()
