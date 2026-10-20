"""Unit tests for the JSONL chat log (ragout/chatlog.py).

No index, no API, no fastapi: chatlog is stdlib-only. AAA pattern,
one behavior per test.
"""

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ragout import chatlog


def make_entry(**over):
    """Minimal valid entry kwargs with an injectable fixed clock."""
    kw = {"query": "how does grapple work?", "answer": "Grapple is ...",
          "hits": [{"text": "grapple chunk",
                    "metadata": {"sourcebook": "srd51", "page": 105},
                    "score": 0.83}],
          "intent": "default", "list_all": False, "k": 5, "width": 5,
          "provider": "gemini", "latency_ms": 1234,
          "settings": {"system": "dnd-5e", "books": "all"},
          "keys_present": {"GEMINI_API_KEY": False},
          "now": lambda: "2026-10-20T12:00:00+00:00"}
    kw.update(over)
    return chatlog.build_chat_entry(**kw)


class BuildEntryTest(unittest.TestCase):
    def test_schema_fields_present(self):
        entry = make_entry()
        for field in ("v", "ts", "query", "answer", "chunks", "sources",
                      "intent", "list_all", "k", "width", "provider",
                      "latency_ms", "settings", "keys_present"):
            self.assertIn(field, entry)

    def test_sources_compacted_from_hits(self):
        entry = make_entry(sources=None)
        self.assertEqual(entry["sources"],
                         [{"sourcebook": "srd51", "page": 105,
                           "score": 0.83}])

    def test_explicit_sources_win(self):
        src = [{"sourcebook": "x", "page": 1, "score": 0.5}]
        self.assertEqual(make_entry(sources=src)["sources"], src)

    def test_injectable_clock_used(self):
        self.assertEqual(make_entry(now=lambda: "FIXED")["ts"], "FIXED")


class RedactionTest(unittest.TestCase):
    def test_key_values_never_logged_only_flags(self):
        entry = make_entry(keys_present={"GEMINI_API_KEY": "sk-real-key"})
        self.assertEqual(entry["keys_present"], {"GEMINI_API_KEY": True})
        self.assertNotIn("sk-real-key", json.dumps(entry))

    def test_secret_fields_stripped_from_settings(self):
        entry = make_entry(settings={"system": "dnd-5e",
                                     "api_keys": {"gemini": "sk-real"},
                                     "GEMINI_API_KEY": "sk-real"})
        dumped = json.dumps(entry)
        self.assertNotIn("sk-real", dumped)
        self.assertNotIn("api_keys", entry["settings"])

    def test_secret_fields_stripped_from_hits(self):
        hits = [{"text": "t", "metadata": {},
                 "x-api-key": "sk-real"}]
        entry = make_entry(hits=hits)
        self.assertNotIn("sk-real", json.dumps(entry))


class AppendReadTest(unittest.TestCase):
    def test_append_writes_single_json_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "chat.jsonl"  # parents auto-created
            target = chatlog.append_entry(make_entry(), path)
            self.assertEqual(target, path)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["query"],
                             "how does grapple work?")

    def test_two_appends_two_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat.jsonl"
            chatlog.append_entry(make_entry(), path)
            chatlog.append_entry(make_entry(query="q2"), path)
            self.assertEqual(len(chatlog.read_entries(path)), 2)

    def test_reader_skips_corrupted_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat.jsonl"
            chatlog.append_entry(make_entry(), path)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("{torn halfway\n")
                fh.write("\n")  # blank lines skipped, not errors
            chatlog.append_entry(make_entry(query="q2"), path)
            got = chatlog.read_entries(path)
            self.assertEqual([e["query"] for e in got],
                             ["how does grapple work?", "q2"])

    def test_reader_missing_file_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(chatlog.read_entries(Path(tmp) / "no.jsonl"),
                             [])

    def test_append_failure_never_raises(self):
        # A directory as target: open("a") fails -> None, no exception.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(chatlog.append_entry(make_entry(), tmp))

    def test_concurrent_appends_all_land(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat.jsonl"
            threads = [threading.Thread(
                target=lambda i=i: [chatlog.append_entry(make_entry(), path)
                                    for _ in range(25)]) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(len(chatlog.read_entries(path)), 8 * 25)


class ResolvePathTest(unittest.TestCase):
    def test_explicit_arg_wins(self):
        got = chatlog.resolve_log_path("/tmp/x.jsonl",
                                       environ={"RAGOUT_CHAT_LOG": "/e.jsonl"})
        self.assertEqual(got, Path("/tmp/x.jsonl"))

    def test_env_overrides_default(self):
        got = chatlog.resolve_log_path(None,
                                       environ={"RAGOUT_CHAT_LOG": "/e.jsonl"})
        self.assertEqual(got, Path("/e.jsonl"))

    def test_default_path(self):
        got = chatlog.resolve_log_path(None, environ={})
        self.assertEqual(got, Path("logs/chat.jsonl"))


if __name__ == "__main__":
    unittest.main()
