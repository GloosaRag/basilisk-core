"""The `basilisk` command (TZ C1.7, C7.1): routing, exit codes, models.

The facade is replaced by a fake engine and model loaders by fakes —
no index, no models, no network, no paid calls.
"""

import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from basilisk import cli, models
from basilisk.api import (
    AskResult,
    ExecutionContext,
    IndexNotReadyError,
    MissingCredentialsError,
    ProviderError,
    SearchResult,
    Status,
    UnknownDomainError,
)
from basilisk.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]

SEARCH = dict(query="q", domain="dnd-5e", hits=[], intent="default",
              intent_confidence=None, list_all=False, k=5, width=5,
              query_lang="en", gate_total=None, gate_kept=None)


class FakeEngine:
    error: Exception | None = None
    seen: dict = {}

    def __init__(self, *a, **kw):
        FakeEngine.seen["ports"] = kw.get("ports")

    def _maybe_fail(self):
        if FakeEngine.error:
            raise FakeEngine.error

    def ask(self, req, credentials, *, context):
        FakeEngine.seen["ask"] = req
        FakeEngine.seen["context"] = context
        self._maybe_fail()
        return AskResult(**SEARCH, answer="Grapple uses Athletics.",
                         provider=req.provider, model="fake", latency_ms=1)

    def search(self, req, credentials, *, context):
        FakeEngine.seen["search"] = req
        FakeEngine.seen["context"] = context
        self._maybe_fail()
        return SearchResult(**SEARCH)

    def status(self):
        return Status(core_version="0", data_dir="/d", index_ready=False,
                      index_chunks=None, embedding_model="e5", domains=["dnd-5e"])


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "RagEngine", FakeEngine), \
            mock.patch("dotenv.load_dotenv"), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class RoutingTest(unittest.TestCase):
    def setUp(self):
        FakeEngine.error, FakeEngine.seen = None, {}

    def test_ask_goes_through_the_facade_with_the_flags(self):
        code, out, _ = run("ask", "How?", "--books", "srd51", "--provider",
                           "groq", "--jev", "--no-intent", "--k", "3")
        self.assertEqual((code, out.strip()), (0, "Grapple uses Athletics."))
        req = FakeEngine.seen["ask"]
        self.assertEqual((req.sources, req.provider, req.use_gate,
                          req.use_intent, req.k), (["srd51"], "groq", True, False, 3))
        self.assertIsNotNone(FakeEngine.seen["ports"].decision_sink)

    def test_search_prints_retrieval_without_an_llm(self):
        code, out, _ = run("search", "q", "--vec")
        self.assertEqual(code, 0)
        self.assertIn("intent=default k=5", out)
        self.assertTrue(FakeEngine.seen["search"].vector_only)

    def test_cli_runs_as_the_local_operator_over_the_library(self):
        for command in ("search", "ask"):
            FakeEngine.seen = {}
            run(command, "q")
            self.assertEqual(FakeEngine.seen["context"],
                             ExecutionContext.local(), command)
            self.assertEqual(FakeEngine.seen["context"].corpus.kind, "library")

    def test_status_is_json(self):
        code, out, _ = run("status")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["index_ready"], False)


class ExitCodeTest(unittest.TestCase):
    def setUp(self):
        FakeEngine.seen = {}

    def test_codes_by_error_class(self):
        cases = [(MissingCredentialsError("no key"), 4, "MISSING_API_KEY"),
                 (IndexNotReadyError("no index"), 3, "INDEX_NOT_READY"),
                 (UnknownDomainError("law"), 2, "UNKNOWN_DOMAIN"),
                 (ProviderError("503"), 1, "PROVIDER_ERROR")]
        for error, code, label in cases:
            FakeEngine.error = error
            got, _, err = run("ask", "q")
            self.assertEqual(got, code, label)
            self.assertIn(f"Error [{label}]", err)
            self.assertNotIn("Traceback", err)
        FakeEngine.error = None

    def test_usage_errors_exit_2(self):
        self.assertEqual(run("ask")[0], 2)  # missing query
        self.assertEqual(run("ask", "q", "--k", "0")[0], 2)
        self.assertEqual(run("nope")[0], 2)

    def test_invalid_request_exits_2(self):
        code, _, err = run("ask", "   ")  # blank query fails validation
        self.assertEqual(code, 2)
        self.assertIn("VALIDATION_ERROR", err)


class ModelsTest(unittest.TestCase):
    def test_required_models_cover_encoder_and_index_pairs(self):
        specs = models.required_models({"srd51": "en"})
        self.assertEqual(specs[0].kind, "encoder")
        pairs = {s.pair for s in specs[1:]}
        self.assertEqual(pairs, {("en", "uk"), ("uk", "en"), ("en", "ru"), ("ru", "en")})

    def test_without_an_index_all_query_language_pairs(self):
        pairs = models.translation_pairs(None)
        self.assertEqual(len(pairs), 6)

    def test_status_reads_the_cache_only(self):
        specs = models.required_models({"b": "ru"})
        states = models.model_status(specs, probe=lambda mid: "uk-ru" in mid)
        self.assertEqual([s.ok for s in states].count(True), 1)
        self.assertTrue(all(s.detail == "not cached" for s in states if not s.ok))

    def test_pull_allows_downloads_only_during_the_call(self):
        seen = []

        def loader(spec):
            seen.append(get_settings().hf_offline)
            if spec.kind == "translation":
                raise RuntimeError("model_unavailable")

        before = get_settings().hf_offline
        states = models.pull_models(models.required_models({"b": "ru"}), loader)
        self.assertTrue(all(flag is False for flag in seen))
        self.assertEqual(get_settings().hf_offline, before)
        self.assertTrue(states[0].ok)
        self.assertTrue(all(not s.ok and s.detail == "model_unavailable"
                            for s in states[1:]))

    def test_models_command_exit_code_reflects_missing_models(self):
        miss = [models.ModelState(models.ModelSpec("encoder", "e5"), False, "x")]
        with mock.patch.object(models, "model_status", return_value=miss):
            self.assertEqual(run("models", "status")[0], 1)


class EntryPointsTest(unittest.TestCase):
    def test_ask_py_and_module_entry_delegate_to_the_cli(self):
        for argv in ([sys.executable, str(ROOT / "ask.py"), "--help"],
                     [sys.executable, "-m", "basilisk", "--help"]):
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  cwd=ROOT, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("usage:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
