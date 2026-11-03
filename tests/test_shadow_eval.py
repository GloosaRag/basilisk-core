"""Privacy-safe shadow evaluation (P03.M04.S01.T04)."""

import contextlib
import hashlib
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unittest.mock import patch

from basilisk.api import Ports, RagEngine
from basilisk.context import AuthorizedCorpus, ExecutionContext
from basilisk.shadow_eval import ShadowPolicy, ShadowSample, ShadowStore, safe_checks


class PolicyTest(unittest.TestCase):
    def test_positive_budgets_only(self):
        with self.assertRaises(ValueError):
            ShadowPolicy(max_samples=0)
        with self.assertRaises(ValueError):
            ShadowPolicy(retention_days=-1)


class SampleTest(unittest.TestCase):
    def test_consent_and_anonymization_are_required(self):
        policy = ShadowPolicy()
        with self.assertRaises(ValueError):
            ShadowSample("s1", "grapple", ("srd51",), False).validate(policy)
        with self.assertRaises(ValueError):
            ShadowSample("s1", "mail me at a@b.c", ("srd51",), True).validate(policy)
        with self.assertRaises(ValueError):
            ShadowSample("s1", "call 1234567890", ("srd51",), True).validate(policy)
        ShadowSample("s1", "grapple rules", ("srd51",), True).validate(policy)


class SafeChecksTest(unittest.TestCase):
    def test_raw_text_and_pii_are_redacted(self):
        self.assertEqual(safe_checks({
            "ok": True, "n": 2, "answer": "x" * 500,
            "email": "a@b.c", "phone": "1234567890",
        }), {"ok": True, "n": 2, "answer": "<redacted>",
             "email": "<redacted>", "phone": "<redacted>"})
        self.assertEqual(safe_checks("not a dict"), {"error": "untyped checks"})
        self.assertEqual(safe_checks({"answer": "short secret"}),
                         {"answer": "<redacted>"})


class StoreTest(unittest.TestCase):
    def temp_store(self, policy=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return ShadowStore(Path(tmp.name) / "shadow", policy)

    def test_evaluate_stores_hashes_only_and_queues_failures(self):
        store = self.temp_store()
        before = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "evals" / "golden_qa.json")
            .read_bytes()).hexdigest()
        samples = [
            ShadowSample("s1", "grapple rules", ("srd51",), True),
            ShadowSample("s2", "fireball damage", ("srd51",), True),
        ]
        run = store.evaluate(
            samples,
            lambda sample: {"citation_ok": sample.sample_id == "s1"},
            run_id="run-1")
        self.assertEqual(len(run.results), 2)
        self.assertEqual(len(run.failures), 1)
        self.assertIsNotNone(run.triage)
        text = (store.root / "run-1" / "results.jsonl").read_text()
        self.assertNotIn("grapple rules", text)
        self.assertIn("query_sha256", text)
        self.assertEqual(
            (store.root / "run-1" / "triage.jsonl").read_text().count("pending"), 1)
        for path in store.root.rglob("*"):
            if path.is_file():
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        after = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "evals" / "golden_qa.json")
            .read_bytes()).hexdigest()
        self.assertEqual(before, after)

    def test_sample_budget_is_enforced_before_writing(self):
        store = self.temp_store(ShadowPolicy(max_samples=1))
        with self.assertRaises(ValueError):
            store.evaluate(
                [ShadowSample("s1", "q1", ("srd51",), True),
                 ShadowSample("s2", "q2", ("srd51",), True)],
                lambda sample: {"ok": True}, run_id="run-2")
        self.assertFalse((store.root / "run-2").exists())

    def test_source_deletion_removes_the_whole_run(self):
        store = self.temp_store()
        store.evaluate(
            [ShadowSample("s1", "q1", ("srd51", "homebrew"), True)],
            lambda sample: {"ok": True}, run_id="run-3")
        self.assertEqual(store.delete_source("srd51"), 1)
        self.assertFalse((store.root / "run-3").exists())

    def test_retention_prunes_old_runs(self):
        store = self.temp_store(ShadowPolicy(retention_days=7))
        old = datetime(2020, 1, 1, tzinfo=UTC)
        store.evaluate(
            [ShadowSample("s1", "q1", ("srd51",), True)],
            lambda sample: {"ok": True}, run_id="run-old", now=old)
        self.assertEqual(store.prune(now=old + timedelta(days=8)), 1)
        self.assertFalse((store.root / "run-old").exists())

    def test_self_exceeding_run_is_removed_and_rejected(self):
        store = self.temp_store(ShadowPolicy(max_bytes=1))
        with self.assertRaises(ValueError):
            store.evaluate(
                [ShadowSample("s1", "q1", ("srd51",), True)],
                lambda sample: {"ok": True}, run_id="run-big")
        self.assertFalse((store.root / "run-big").exists())

    def test_unreadable_metadata_uses_results_for_source_deletion(self):
        store = self.temp_store()
        store.evaluate(
            [ShadowSample("s1", "q1", ("srd51",), True)],
            lambda sample: {"ok": True}, run_id="run-meta")
        (store.root / "run-meta" / "run.json").unlink()
        self.assertEqual(store.delete_source("srd51"), 1)
        self.assertFalse((store.root / "run-meta").exists())

    def test_unreadable_run_without_results_fails_closed(self):
        store = self.temp_store()
        (store.root / "run-bad").mkdir()
        with self.assertRaises(ValueError):
            store.delete_source("srd51")

    def test_non_dict_run_metadata_fails_closed(self):
        store = self.temp_store()
        run = store.root / "run-bad"
        run.mkdir()
        (run / "run.json").write_text("[]")
        with self.assertRaises(ValueError):
            store.delete_source("srd51")

    def test_invalid_run_id_costs_no_evaluator_call(self):
        store = self.temp_store()
        calls = []
        for run_id in (".", "..", "../x"):
            with self.assertRaises(ValueError):
                store.evaluate(
                    [ShadowSample("s1", "q1", ("srd51",), True)],
                    lambda sample: calls.append(sample) or {"ok": True},
                    run_id=run_id)
        self.assertEqual(calls, [])

    def test_store_root_must_be_outside_the_repository(self):
        with self.assertRaises(ValueError):
            ShadowStore(Path(__file__).resolve().parents[1] / "scratch" / "shadow")


class PortHookTest(unittest.TestCase):
    def test_deleter_is_called_and_typed(self):
        calls = []

        def delete(source_id):
            calls.append(source_id)
            return 2

        engine = RagEngine(ports=Ports(shadow_artifact_deleter=delete))
        engine._delete_shadow_artifacts("srd51")
        self.assertEqual(calls, ["srd51"])

        bad = RagEngine(ports=Ports(shadow_artifact_deleter=lambda s: "two"))
        with self.assertRaises(TypeError):
            bad._delete_shadow_artifacts("srd51")

    def test_delete_document_cleans_artifacts_before_removal(self):
        calls = []

        def delete(source_id):
            calls.append(f"delete:{source_id}")
            return 1

        def remove(*args, **kwargs):
            calls.append("remove")
            return True

        engine = RagEngine(ports=Ports(shadow_artifact_deleter=delete))
        context = ExecutionContext.local(
            AuthorizedCorpus.of_notebook("nb-1", sources=("s1",)))
        with patch("basilisk.index.remove_document", side_effect=remove):
            engine.delete_document("s1", context=context)
        self.assertEqual(calls, ["delete:s1", "remove"])

    def test_cleanup_failure_aborts_before_removal(self):
        def delete(source_id):
            raise RuntimeError("storage down")

        engine = RagEngine(ports=Ports(shadow_artifact_deleter=delete))
        context = ExecutionContext.local(
            AuthorizedCorpus.of_notebook("nb-1", sources=("s1",)))
        with patch("basilisk.index.remove_document") as remove:
            with self.assertRaises(RuntimeError):
                engine.delete_document("s1", context=context)
        remove.assert_not_called()

    def test_revoke_source_cleans_artifacts_before_revocation(self):
        calls = []

        def delete(source_id):
            calls.append(f"delete:{source_id}")
            return 1

        def revoke(*args, **kwargs):
            calls.append("revoke")
            return 1

        engine = RagEngine(ports=Ports(
            shadow_artifact_deleter=delete,
            access_authorizer=lambda request, context: True))
        context = ExecutionContext.local(
            AuthorizedCorpus.of_notebook("nb-1", sources=("s1",)))
        with patch("basilisk.index._read_live", return_value=(None, None)), \
                patch("basilisk.index._write_lock",
                      return_value=contextlib.nullcontext()), \
                patch("basilisk.lifecycle.revoke_locked", side_effect=revoke):
            engine.revoke_source("s1", context=context)
        self.assertEqual(calls, ["delete:s1", "revoke"])


if __name__ == "__main__":
    unittest.main()
