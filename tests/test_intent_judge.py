"""Intent only with a judge; refusals are a domain policy (TZ C8.2,
audit CORE-27).

Without a Jev key every request logged "[intent routing skipped
(RuntimeError)]". No key now means no judge: quiet. A domain may answer
out_of_scope / chitchat without retrieval; D&D does not (measured false
positives). Fakes only.
"""

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import pipeline
from basilisk.credentials import MissingKeyError, require_key
from basilisk.domain import get_adapter, register, unregister
from toy_domain import TOY


def detect(label, confidence):
    return lambda q: {"intent": label, "confidence": confidence}


class QuietWithoutKeyTest(unittest.TestCase):
    def test_no_key_skips_intent_without_a_warning(self):
        with self.assertNoLogs(pipeline.log, "WARNING"):
            out = pipeline.resolve_intent_detail("Які раси?", jev_api_key=None)
        self.assertEqual(out, ("default", False, None))

    def test_retrieve_without_key_logs_no_warning(self):
        opts = pipeline.QueryOptions(fanout_fn=lambda q, **kw: [],
                                     query_lang_detect_fn=lambda q: "uk")
        with self.assertNoLogs(pipeline.log, "WARNING"):
            pipeline.retrieve("Які раси?", opts)

    def test_a_real_judge_failure_still_warns(self):
        def boom(q):
            raise TimeoutError("jev down")

        with self.assertLogs(pipeline.log, "WARNING") as logs:
            pipeline.resolve_intent_detail("q", detect_fn=boom)
        self.assertIn("TimeoutError", logs.output[0])

    def test_missing_key_is_still_a_runtime_error_naming_the_variable(self):
        with self.assertRaisesRegex(MissingKeyError, "TYPESAFE_API_KEY"):
            require_key(None, "typesafe")
        self.assertTrue(issubclass(MissingKeyError, RuntimeError))


class RefuseIntentsTest(unittest.TestCase):
    def setUp(self):
        register(dataclasses.replace(TOY, refuse_intents={"out_of_scope"}))
        self.addCleanup(unregister, TOY.id)
        self.searched = []

    def retrieve(self, label, confidence, system=TOY.id):
        def fanout(q, **kw):
            self.searched.append(q)
            return [{"id": "h", "text": "t", "metadata": {}}]

        return pipeline.retrieve("What is the weather?", pipeline.QueryOptions(
            system=system, detect_fn=detect(label, confidence),
            fanout_fn=fanout, query_lang_detect_fn=lambda q: "en"))

    def test_confident_refused_intent_skips_retrieval(self):
        res = self.retrieve("out_of_scope", 0.9)
        self.assertEqual((res.intent, res.hits, self.searched),
                         ("out_of_scope", [], []))
        self.assertEqual(res.intent_confidence, 0.9)

    def test_unsure_or_unlisted_intents_still_retrieve(self):
        self.assertEqual(self.retrieve("out_of_scope", 0.2).intent, "default")
        self.assertEqual(self.retrieve("chitchat", 0.99).intent, "default")
        self.assertEqual(len(self.searched), 2)

    def test_dnd_refuses_nothing(self):
        self.assertEqual(get_adapter("dnd-5e").refuse_intents, frozenset())
        res = self.retrieve("out_of_scope", 0.99, system="dnd-5e")
        self.assertEqual(res.intent, "default")
        self.assertTrue(res.hits)

    def test_only_refusable_labels_are_accepted(self):
        with self.assertRaises(ValueError):
            dataclasses.replace(TOY, refuse_intents={"list_all"})


if __name__ == "__main__":
    unittest.main()
