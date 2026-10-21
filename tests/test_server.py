"""Endpoint tests for the Step 6 web backend (ragout/server.py).

Core is FULLY mocked: no index, no LLM API, no translation models.
- /chat + /chat/stream stub run_chat_sync (pipeline + provider).
- /search stubs retrieve().
- Parity tests run the REAL pipeline with stubbed leaves (fanout fn,
  answer fn, intent detector, gate) to prove the server keeps CLI
  width-invariant + fail-safe behavior.
- The chat log is redirected to a tmp file via RAGOUT_CHAT_LOG so no
  test touches logs/chat.jsonl.

TestClient is used WITHOUT a context manager on purpose: entering the
client would run lifespan pre-warm (translation model downloads). The
/health tests assert the pre-warm status passthrough directly.

AAA pattern, one behavior per test (test-coverage.md). JSON-only
request contract: bodies are JSON ChatRequest; unknown extra fields
(e.g. frontend's primary-language) must NOT 422.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient

from ragout import server as web
from ragout.pipeline import QueryResult, Retrieval

SECRET = "sk-live-SECRET-VALUE-12345"


def make_hit(i=0, book="srd51"):
    """One canned retrieval chunk (same shape as fanout_search hits)."""
    return {"id": f"{book}-p1-{i}", "text": f"chunk {i}",
            "metadata": {"sourcebook": book, "page": 100 + i},
            "score": 0.9 - i * 0.1}


def canned_result(query="how does grapple work?", n_hits=2):
    """Canned QueryResult standing in for the whole pipeline."""
    hits = [make_hit(i) for i in range(n_hits)]
    return QueryResult(query=query, answer="Canned answer about grapple.",
                       hits=hits, intent="default", list_all=False,
                       k=5, width=5)


def fake_run(result):
    """run_chat_sync stub: ignores provider/opts/keys, returns result."""
    def _run(query, provider, opts, keys):
        return result
    return _run


def parse_sse(text):
    """SSE wire text -> [{event, data}]; data JSON-decoded (server always
    JSON-encodes data, including strings). Pure test helper."""
    events = []
    for block in text.strip().split("\n\n"):
        event, data_lines = None, []
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        payload = "\n".join(data_lines)
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            pass
        events.append({"event": event, "data": payload})
    return events


class ServerTestBase(unittest.TestCase):
    """Fresh client per test; chat log redirected to tmp (never the repo)."""

    def setUp(self):
        # Arrange (shared): isolated log file + client without lifespan.
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log_path = str(Path(self.tmp.name) / "chat.jsonl")
        patcher = mock.patch.dict(os.environ,
                                  {"RAGOUT_CHAT_LOG": self.log_path})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(web.app)

    def read_log(self):
        from ragout import chatlog
        return chatlog.read_entries(self.log_path)


class HealthTest(ServerTestBase):
    def test_health_returns_ok_envelope_with_prewarm(self):
        # Arrange: known prewarm state (restore after — app state is global).
        saved = web.app.state.prewarm
        web.app.state.prewarm = {"status": "ready",
                                 "pairs": {"en->uk": True}}
        self.addCleanup(setattr, web.app.state, "prewarm", saved)
        # Act.
        resp = self.client.get("/health")
        # Assert: success envelope (api-design: data + meta).
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["data"]["status"], "ok")
        self.assertEqual(body["data"]["prewarm"]["status"], "ready")
        self.assertIn("timestamp", body["meta"])

    def test_health_ok_before_prewarm_runs(self):
        # Arrange: fresh boot — lifespan never ran (edge: no warm yet).
        saved = web.app.state.prewarm
        web.app.state.prewarm = {"status": "not_started", "pairs": {}}
        self.addCleanup(setattr, web.app.state, "prewarm", saved)
        # Act.
        resp = self.client.get("/health")
        # Assert: still 200, prewarm status visible (readiness signal).
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["data"]["prewarm"]["status"],
                         "not_started")

    def test_index_serves_chat_ui(self):
        # Arrange: nothing (template from subtask 04).
        # Act.
        resp = self.client.get("/")
        # Assert: HTML page boots (frontend wiring smoke test).
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers["content-type"])


class ChatContractTest(ServerTestBase):
    def test_chat_rejects_form_body_json_only(self):
        # Arrange: urlencoded form (what htmx posts by default).
        # Act.
        resp = self.client.post("/chat/stream", data={"query": "hi"})
        # Assert: JSON ChatRequest only — form is not accepted (use 422).
        # (Any endpoint sharing the model proves the contract; stream
        # chosen so success-path tests below stay JSON-focused.)
        self.assertEqual(resp.status_code, 422)

    def test_chat_ignores_unknown_extra_fields(self):
        # Arrange: frontend sends primary-language + future flags.
        payload = {"query": "grapple?", "primary-language": "uk",
                   "future-flag": True}
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(canned_result())):
            resp = self.client.post("/chat", json=payload)
        # Assert: extras tolerated (Pydantic ignore), not a 422.
        self.assertEqual(resp.status_code, 200)


class ChatSuccessTest(ServerTestBase):
    def test_chat_success_envelope_shape(self):
        # Arrange: stubbed core.
        result = canned_result()
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(result)):
            resp = self.client.post("/chat", json={"query": result.query})
        # Assert: data envelope carries the full answer payload + meta.
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        data = body["data"]
        self.assertEqual(data["query"], result.query)
        self.assertEqual(data["answer"], "Canned answer about grapple.")
        self.assertEqual(data["intent"], "default")
        self.assertEqual((data["k"], data["width"]), (5, 5))
        self.assertEqual(data["provider"], "gemini")
        self.assertIsInstance(data["latency_ms"], int)
        self.assertIn("timestamp", body["meta"])
        # Sources are compact (no chunk text duplicated there).
        self.assertEqual(data["sources"],
                         [{"sourcebook": "srd51", "page": 100,
                           "score": 0.9},
                          {"sourcebook": "srd51", "page": 101,
                           "score": 0.8}])
        self.assertEqual(len(data["chunks"]), 2)

    def test_chat_writes_jsonl_log_entry(self):
        # Arrange: stubbed core, isolated log file (see setUp).
        result = canned_result()
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(result)):
            resp = self.client.post("/chat", json={"query": result.query})
        # Assert: one JSONL line with the log schema (query->chunks->
        # answer->sources->latency + settings + keys_present).
        self.assertEqual(resp.status_code, 200)
        entries = self.read_log()
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        for field in ("v", "ts", "query", "answer", "chunks", "sources",
                      "intent", "list_all", "k", "width", "provider",
                      "latency_ms", "settings", "keys_present"):
            self.assertIn(field, entry)
        self.assertEqual(entry["query"], result.query)
        self.assertEqual(entry["answer"], "Canned answer about grapple.")

    def test_chat_log_redacts_api_keys(self):
        # Arrange: BYOK secrets in body AND headers (must never hit disk).
        payload = {"query": "grapple?",
                   "api_keys": {"gemini": SECRET, "groq": "", "typesafe": ""}}
        headers = {"X-Groq-Api-Key": "sk-header-SECRET-67890"}
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(canned_result("grapple?"))):
            resp = self.client.post("/chat", json=payload, headers=headers)
        # Assert: secrets absent from the raw file; only presence flags kept.
        self.assertEqual(resp.status_code, 200)
        raw = Path(self.log_path).read_text(encoding="utf-8")
        self.assertNotIn(SECRET, raw)
        self.assertNotIn("sk-header-SECRET-67890", raw)
        entry = self.read_log()[0]
        self.assertTrue(entry["keys_present"]["GEMINI_API_KEY"])
        self.assertTrue(entry["keys_present"]["GROQ_API_KEY"])
        for value in entry["keys_present"].values():
            self.assertIsInstance(value, bool)


class ChatErrorTest(ServerTestBase):
    def test_chat_empty_query_is_400(self):
        # Arrange: blank query (negative: client validation gap).
        # Act.
        resp = self.client.post("/chat", json={"query": ""})
        # Assert: error envelope (api-design: error + meta), no core call.
        self.assertEqual(resp.status_code, 400)
        body = resp.json()
        self.assertEqual(body["error"]["code"], "EMPTY_QUERY")
        self.assertIn("timestamp", body["meta"])

    def test_chat_whitespace_query_is_400(self):
        # Arrange: spaces only (edge: looks non-empty, means nothing).
        # Act.
        resp = self.client.post("/chat", json={"query": "   "})
        # Assert.
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["error"]["code"], "EMPTY_QUERY")

    def test_chat_unknown_provider_is_400(self):
        # Arrange: provider outside PROVIDERS (negative: bad config).
        # Act.
        resp = self.client.post("/chat",
                                json={"query": "grapple?",
                                      "provider": "nope"})
        # Assert: user-fixable 400, never a 500.
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["error"]["code"], "UNKNOWN_PROVIDER")

    def test_chat_provider_failure_is_502(self):
        # Arrange: core raises (bad key, retired model — upstream fault).
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=RuntimeError("bad key")):
            resp = self.client.post("/chat", json={"query": "grapple?"})
        # Assert: 502 (not 500: our code is fine, upstream failed).
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(resp.json()["error"]["code"], "PROVIDER_ERROR")

    def test_chat_errors_write_no_log_line(self):
        # Arrange: failing core.
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=RuntimeError("bad key")):
            self.client.post("/chat", json={"query": "grapple?"})
        # Assert: errors carry no answer -> schema requires none logged.
        self.assertEqual(self.read_log(), [])


class PrewarmVisibilityTest(unittest.TestCase):
    def test_timed_ensure_records_cached_pair(self):
        record = {}
        with mock.patch("ragout.translate.translate", return_value="тест"):
            ok = web._timed_ensure("en", "uk", record)
        self.assertTrue(ok)
        self.assertEqual(record["en->uk"]["source"], "cached")
        self.assertTrue(record["en->uk"]["ok"])
        self.assertIsInstance(record["en->uk"]["seconds"], float)

    def test_timed_ensure_failure_recorded_never_raises(self):
        record = {}
        with mock.patch("ragout.translate.translate",
                        side_effect=RuntimeError("hub down")):
            ok = web._timed_ensure("uk", "ru", record)
        self.assertFalse(ok)
        self.assertEqual(record["uk->ru"]["source"], "error")

    def test_prewarm_status_carries_details_and_bool_pairs(self):
        with mock.patch("ragout.retrieve.load_lang_map",
                        return_value={"srd51": "en"}), \
             mock.patch("ragout.translate.translate", return_value="x"):
            status = web.prewarm_translations_sync()
        self.assertEqual(status["status"], "ready")
        self.assertTrue(all(v is True for v in status["pairs"].values()))
        self.assertEqual(set(status["details"]), set(status["pairs"]))

    def test_configure_logging_is_idempotent(self):
        logger = web.configure_logging()
        before = len(logger.handlers)
        web.configure_logging()
        self.assertEqual(len(logger.handlers), before)
        self.assertTrue(any(getattr(h, "_ragout", False) for h in logger.handlers))


class DebugFieldsTest(ServerTestBase):
    def test_chat_payload_carries_debug_fields(self):
        # Arrange: pipeline result with every debug field set.
        hit = make_hit(0)
        result = QueryResult(query="Як працює захоплення?", answer="A.",
                             hits=[hit], intent="default", k=5, width=5,
                             query_lang="uk", intent_confidence=0.42,
                             gated=[{"hit": hit, "answers": {"is_relevant": 0.9},
                                     "route": "include"}])
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(result)):
            data = self.client.post("/chat",
                                    json={"query": result.query}).json()["data"]
        # Assert: language, confidence, compact gate records (no chunk text).
        self.assertEqual(data["query_lang"], "uk")
        self.assertEqual(data["intent_confidence"], 0.42)
        self.assertEqual(data["gated"], [{"id": hit["id"], "sourcebook": "srd51",
                                          "page": 100, "route": "include",
                                          "answers": {"is_relevant": 0.9}}])

    def test_debug_fields_null_when_stages_off(self):
        # Arrange: defaults (no detector, gate off).
        result = canned_result()
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(result)):
            data = self.client.post("/chat",
                                    json={"query": result.query}).json()["data"]
        # Assert (negative case): null renders as '—' in the panel.
        self.assertIsNone(data["query_lang"])
        self.assertIsNone(data["intent_confidence"])
        self.assertIsNone(data["gated"])

    def test_gate_summary_none_stays_none(self):
        self.assertIsNone(web.gate_summary(None))
        self.assertEqual(web.gate_summary([]), [])


class SearchTest(ServerTestBase):
    def _stub_retrieve(self):
        hits = [make_hit(0), make_hit(1)]
        return Retrieval(hits=hits, intent="default", list_all=False,
                         k=5, width=5)

    def test_search_returns_chunks_shape(self):
        # Arrange: stubbed retrieval.
        # Act.
        with mock.patch.object(web, "retrieve",
                               return_value=self._stub_retrieve()):
            resp = self.client.post("/search", json={"query": "grapple?"})
        # Assert: chunks + retrieval context for the expander UI.
        self.assertEqual(resp.status_code, 200)
        data = resp.json()["data"]
        self.assertEqual(data["query"], "grapple?")
        self.assertEqual(len(data["chunks"]), 2)
        self.assertEqual(data["chunks"][0]["text"], "chunk 0")
        self.assertEqual((data["k"], data["width"]), (5, 5))
        self.assertEqual(data["intent"], "default")
        self.assertIn("timestamp", resp.json()["meta"])

    def test_search_empty_query_is_400(self):
        # Arrange: blank query (negative).
        # Act.
        resp = self.client.post("/search", json={"query": ""})
        # Assert.
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["error"]["code"], "EMPTY_QUERY")

    def test_search_ignores_unknown_extra_fields(self):
        # Arrange: frontend extras (same tolerance contract as /chat).
        payload = {"query": "grapple?", "primary-language": "uk"}
        # Act.
        with mock.patch.object(web, "retrieve",
                               return_value=self._stub_retrieve()):
            resp = self.client.post("/search", json=payload)
        # Assert: not a 422.
        self.assertEqual(resp.status_code, 200)


class StreamTest(ServerTestBase):
    def test_stream_token_then_done_framing(self):
        # Arrange: stubbed core, multi-word answer (several token events).
        result = canned_result()
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(result)):
            resp = self.client.post("/chat/stream",
                                    json={"query": result.query})
        # Assert: SSE content type; token* then done; no error event.
        self.assertIn("text/event-stream", resp.headers["content-type"])
        events = parse_sse(resp.text)
        kinds = [e["event"] for e in events]
        self.assertGreaterEqual(kinds.count("token"), 1)
        self.assertEqual(kinds[-1], "done")
        self.assertNotIn("error", kinds)
        first_token = next(e for e in events if e["event"] == "token")
        self.assertIn("text", first_token["data"])

    def test_stream_done_matches_chat_shape(self):
        # Arrange: same stub for both endpoints.
        result = canned_result()
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(result)):
            chat_data = self.client.post(
                "/chat", json={"query": result.query}).json()["data"]
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=fake_run(result)):
            stream_resp = self.client.post("/chat/stream",
                                           json={"query": result.query})
        # Assert: done payload IDENTICAL to /chat data (same render path;
        # latency_ms excluded — each call measures its own clock).
        done = parse_sse(stream_resp.text)[-1]["data"]
        for key in ("query", "answer", "sources", "chunks", "intent",
                    "list_all", "k", "width", "provider", "query_lang",
                    "intent_confidence", "gated"):
            self.assertEqual(done[key], chat_data[key], key)
        self.assertIsInstance(done["latency_ms"], int)
        self.assertIsInstance(chat_data["latency_ms"], int)

    def test_stream_empty_query_error_event(self):
        # Arrange: blank query (negative: SSE keeps HTTP 200, error event).
        # Act.
        resp = self.client.post("/chat/stream", json={"query": ""})
        # Assert.
        self.assertEqual(resp.status_code, 200)
        events = parse_sse(resp.text)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "error")
        self.assertEqual(events[0]["data"]["code"], "EMPTY_QUERY")

    def test_stream_unknown_provider_error_event(self):
        # Arrange: bad provider (negative).
        # Act.
        resp = self.client.post("/chat/stream",
                                json={"query": "grapple?",
                                      "provider": "nope"})
        # Assert.
        events = parse_sse(resp.text)
        self.assertEqual(events[-1]["event"], "error")
        self.assertEqual(events[-1]["data"]["code"], "UNKNOWN_PROVIDER")

    def test_stream_provider_failure_error_event(self):
        # Arrange: core raises mid-request (negative: upstream fault).
        # Act.
        with mock.patch.object(web, "run_chat_sync",
                               side_effect=RuntimeError("bad key")):
            resp = self.client.post("/chat/stream",
                                    json={"query": "grapple?"})
        # Assert: error event (never a hung stream), no done event.
        events = parse_sse(resp.text)
        self.assertEqual(events[-1]["event"], "error")
        self.assertEqual(events[-1]["data"]["code"], "PROVIDER_ERROR")
        self.assertNotIn("done", [e["event"] for e in events])


class WidthParityTest(ServerTestBase):
    """Server keeps CLI pipeline behavior: REAL pipeline, stubbed leaves.

    Stubs: fanout_search (records k, returns canned hits), answer()
    (canned text), detect_intent (offline default), gate (passthrough or
    boom). Real provider objects constructed but never called.
    """

    def _leaves(self, gate_behavior="passthrough"):
        fanout_calls = []

        def fanout(query, **kwargs):
            fanout_calls.append({"query": query, **kwargs})
            return [make_hit(0), make_hit(1)]

        def detect(query):
            return {"intent": "default", "confidence": 0.0,
                    "probs": {}, "model": "fake"}

        if gate_behavior == "boom":
            def gate(query, hits):
                raise RuntimeError("jev down")
        else:
            def gate(query, hits):
                return [{"hit": h, "answers": [], "route": "include"}
                        for h in hits]

        patches = [
            mock.patch("ragout.pipeline.fanout_search",
                       side_effect=fanout),
            mock.patch("ragout.pipeline.answer",
                       side_effect=lambda q, hits, p, **kw: "Canned."),
            mock.patch("ragout.decide.detect_intent", side_effect=detect),
            mock.patch("ragout.decide.gate", side_effect=gate),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return fanout_calls

    def test_default_request_retrieves_k5(self):
        # Arrange: real pipeline, stubbed leaves (CLI parity rig).
        fanout_calls = self._leaves()
        # Act.
        resp = self.client.post("/chat", json={"query": "grapple?"})
        # Assert: no-gate path retrieves exactly k (width == k == 5,
        # same as the CLI default).
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(fanout_calls[0]["k"], 5)
        data = resp.json()["data"]
        self.assertEqual((data["k"], data["width"]), (5, 5))
        self.assertEqual(data["answer"], "Canned.")

    def test_gate_request_widens_to_10(self):
        # Arrange: jev on (CLI --jev parity: width 10 judges breadth).
        fanout_calls = self._leaves()
        # Act.
        resp = self.client.post("/chat",
                                json={"query": "grapple?", "jev": True})
        # Assert: gate sees width candidates, answer uses kept hits.
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(fanout_calls[0]["k"], 10)
        data = resp.json()["data"]
        self.assertEqual((data["k"], data["width"]), (5, 10))
        self.assertEqual(len(data["chunks"]), 2)

    def test_gate_failure_falls_back_to_ungated(self):
        # Arrange: Jev down (negative: fail-safe, like the CLI).
        fanout_calls = self._leaves(gate_behavior="boom")
        # Act.
        resp = self.client.post("/chat",
                                json={"query": "grapple?", "jev": True})
        # Assert: still 200 with ungated hits (never an error envelope).
        self.assertEqual(resp.status_code, 200)
        data = resp.json()["data"]
        self.assertEqual(data["answer"], "Canned.")
        self.assertEqual(len(data["chunks"]), 2)
        self.assertEqual(fanout_calls[0]["k"], 10)


if __name__ == "__main__":
    unittest.main()
