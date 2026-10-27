"""Ingest/index CLIs and the missing-manifest error (TZ C4.1, C6.2).

The old ingest CLI wrote every PDF as sourcebook "srd51" over the SRD file
(audit CORE-56); retrieval silently fell back to the SRD corpus without a
manifest. parse_pdf is faked: no PDF parsing, no Jev calls.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import ingest, retrieve, settings
from basilisk.settings import Settings


def run_cli(argv, data_dir):
    calls = []

    def fake_parse(pdf, **kw):
        calls.append((pdf, kw))
        return [{"text": "t", "system": kw["system"],
                 "sourcebook": kw["sourcebook"], "page": 0}]

    err = io.StringIO()
    with settings.override(Settings(data_dir=data_dir)), \
            patch.object(ingest, "parse_pdf", fake_parse), \
            patch("dotenv.load_dotenv", lambda *a, **k: False), \
            contextlib.redirect_stderr(err):
        try:
            ingest.main(argv)
            code = 0
        except SystemExit as e:
            code = e.code
    return code, calls, err.getvalue()


class IngestCliTest(unittest.TestCase):
    def test_writes_source_id_file_under_processed(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            code, calls, _ = run_cli(["book.pdf", "--source-id", "mybook"],
                                     data)
            out = data / "processed" / "mybook.jsonl"
            row = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(calls[0][1]["sourcebook"], "mybook")
        self.assertEqual(calls[0][1]["system"], "dnd-5e")  # only domain
        self.assertEqual(row["sourcebook"], "mybook")

    def test_source_id_is_required_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, calls, err = run_cli(["book.pdf"], Path(tmp))
            self.assertEqual((code, calls), (2, []))
            self.assertIn("--source-id", err)
            code, calls, err = run_cli(["b.pdf", "--source-id", "Bad Id"],
                                       Path(tmp))
            self.assertEqual((code, calls), (2, []))
            self.assertIn("Bad Id", err)

    def test_unknown_domain_is_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, calls, err = run_cli(
                ["b.pdf", "--source-id", "b", "--domain", "nope"], Path(tmp))
        self.assertEqual((code, calls), (2, []))
        self.assertIn("unknown domain 'nope'", err)


class ManifestRequiredTest(unittest.TestCase):
    def test_missing_manifest_is_a_clear_error_not_a_default_corpus(self):
        with tempfile.TemporaryDirectory() as tmp, \
                settings.override(Settings(data_dir=Path(tmp))):
            with self.assertRaisesRegex(RuntimeError,
                                        "manifest missing.*basilisk.index"):
                retrieve._index_books()


if __name__ == "__main__":
    unittest.main()
