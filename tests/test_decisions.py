"""Decision sink port (TZ C3.4, audit CORE-14).

The library records no Jev decisions by itself; a sink failure never
changes a decision; raw queries stay out of the trail by default. Fake
judge client — no network, no key.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from basilisk import decide, pipeline, settings
from basilisk.api import ExecutionContext, Ports, RagEngine, SearchRequest
from basilisk.credentials import Credentials
from basilisk.decisions import BoundSink, JsonlSink, NullSink, cli_sink, emit, redact_query
from basilisk.settings import Settings


class Recorder:
    def __init__(self):
        self.rows = []

    def record(self, entry):
        self.rows.append(dict(entry))


class Broken:
    def record(self, entry):
        raise OSError("read-only file system")


def fake_intent_client(choice="list_all", confidence=0.9):
    answer = SimpleNamespace(choice=choice, confidence=confidence,
                             probabilities={choice: confidence})
    resp = SimpleNamespace(answers={"intent": answer},
                           usage=SimpleNamespace(input_tokens=12))
    return SimpleNamespace(system_one=lambda **kw: resp)


class SinkTest(unittest.TestCase):
    def test_jsonl_sink_redacts_the_query_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            JsonlSink(path).record({"kind": "intent", "query": "секрет"})
            row = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("query", row)
        self.assertEqual(row["query_chars"], 6)
        self.assertEqual(len(row["query_sha256"]), 16)

    def test_raw_query_only_when_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            JsonlSink(path, include_query=True).record({"query": "q"})
            self.assertEqual(json.loads(path.read_text())["query"], "q")

    def test_bound_sink_adds_the_request_id(self):
        rec = Recorder()
        BoundSink(rec, request_id="req-1").record({"kind": "gate"})
        self.assertEqual(rec.rows, [{"kind": "gate", "request_id": "req-1"}])

    def test_emit_swallows_sink_failures_and_ignores_no_sink(self):
        emit(None, {"k": 1})
        with self.assertLogs("basilisk.decisions", "WARNING") as logs:
            emit(Broken(), {"k": 1})
        self.assertIn("OSError", logs.output[0])

    def test_redact_query_is_pure(self):
        entry = {"query": "q", "k": 1}
        redact_query(entry)
        self.assertEqual(entry, {"query": "q", "k": 1})

    def test_cli_sink_respects_the_switch(self):
        off = Settings(data_dir=Path("/tmp/x"), decision_log=False)
        self.assertIsInstance(cli_sink(off), NullSink)
        on = Settings(data_dir=Path("/tmp/x"))
        self.assertEqual(cli_sink(on).path, on.decision_log_path)


class JudgeWithSinkTest(unittest.TestCase):
    def test_a_failing_sink_does_not_disable_intent(self):
        with mock.patch.object(decide, "_client",
                               return_value=fake_intent_client()):
            det = decide.detect_intent("list all spells", sink=Broken())
        self.assertEqual(det["intent"], "list_all")

    def test_the_library_writes_nothing_without_a_sink(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Settings(data_dir=Path(tmp), decision_log=True)
            with settings.override(s), mock.patch.object(
                    decide, "_client", return_value=fake_intent_client()):
                decide.detect_intent("q")
            self.assertFalse(s.decision_log_path.exists())

    def test_intent_decision_reaches_the_sink(self):
        rec = Recorder()
        with mock.patch.object(decide, "_client",
                               return_value=fake_intent_client("default", 0.7)):
            decide.detect_intent("how to grapple", sink=rec)
        self.assertEqual(rec.rows[0]["kind"], "intent")
        self.assertEqual(rec.rows[0]["intent"], "default")

    def test_a_failing_sink_does_not_disable_the_gate(self):
        hit = {"id": "h1", "text": "t", "metadata": {"sourcebook": "s", "page": 1}}
        answers = {name: SimpleNamespace(noul=1.0) for name in ("a", "b")}
        resp = SimpleNamespace(answers=answers, usage=None)
        client = SimpleNamespace(system_one=lambda **kw: resp)
        with mock.patch.object(decide, "route", return_value="include"):
            out = decide._gate_one(client, {"a": None, "b": None}, "q", hit,
                                   "m", sink=Broken())
        self.assertEqual(out["route"], "include")


class SinkWiringTest(unittest.TestCase):
    def test_pipeline_passes_the_sink_to_the_intent_judge(self):
        sink = Recorder()
        with mock.patch.object(decide, "detect_intent",
                               return_value={"intent": "default",
                                             "confidence": 0.9}) as det:
            pipeline.resolve_intent_detail("q", sink=sink)
        self.assertIs(det.call_args.kwargs["sink"], sink)

    def test_ports_carry_the_sink_into_query_options(self):
        sink = Recorder()
        engine = RagEngine(ports=Ports(decision_sink=sink))
        opts = engine._options(SearchRequest(query="q"), None, Credentials(),
                               ExecutionContext.local())
        self.assertIs(opts.decision_sink, sink)


if __name__ == "__main__":
    unittest.main()
