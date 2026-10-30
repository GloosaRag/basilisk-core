"""Keep the proven default (Master TZ v2 P02.M01.S02.T03).

- One flag, BASILISK_INGEST_PROFILE, returns ingest to the baseline
  (PyMuPDF, 800/120): under `baseline` (the default) an experimental
  option — Docling, another chunk size — is ignored with a warning.
  `experimental` lets it through.
- The same document is not re-indexed while the manifest that made it
  (parser and chunker versions) is unchanged; when it changes, the
  document is rebuilt in place, in one build switch.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from basilisk import docling_parser, index, settings
from basilisk.ingest import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    PARSER_VERSION,
    chunker_version,
    ingest_document,
    parse_pdf,
)
from basilisk.settings import Settings
from tests.test_incremental_index import DocumentsCase, doc_chunks
from tests.test_ingest_document import pdf_bytes
from tests.test_parsers import BODY, _box, _Doc, _Prov, _Text


def profile(name: str, tmp: str) -> Settings:
    return Settings(data_dir=Path(tmp) / "data", ingest_profile=name)


class ProfileFlagTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def under(self, name: str):
        ctx = settings.override(profile(name, self.tmp.name))
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_the_default_profile_is_the_baseline(self):
        self.assertEqual(Settings(data_dir=Path(self.tmp.name)).ingest_profile,
                         "baseline")
        env = {"BASILISK_INGEST_PROFILE": "experimental"}
        self.assertEqual(Settings.from_env(env).ingest_profile, "experimental")
        with self.assertRaisesRegex(ValueError, "ingest_profile"):
            Settings(data_dir=Path(self.tmp.name), ingest_profile="wild")

    def test_baseline_ignores_docling_without_calling_it(self):
        self.under("baseline")
        with mock.patch.object(docling_parser, "convert",
                               side_effect=AssertionError("called")), \
                self.assertLogs("basilisk.ingest", "WARNING") as logs:
            result = ingest_document(pdf_bytes([BODY]), domain=None,
                                     doc_id="book", parser="docling")
        self.assertEqual(result.parser_version, PARSER_VERSION)
        self.assertNotIn("PARSER_FALLBACK", result.warnings)
        self.assertIn("baseline", "\n".join(logs.output))

    def test_experimental_lets_docling_through(self):
        self.under("experimental")
        doc = _Doc([_Text("text", BODY, [_Prov(1, _box(58, 700))])])
        with mock.patch.object(docling_parser, "convert", return_value=doc), \
                mock.patch.object(docling_parser, "version",
                                  return_value="docling-9.9"):
            result = ingest_document(pdf_bytes([BODY]), domain=None,
                                     doc_id="book", parser="docling")
        self.assertEqual(result.parser_version, "docling-9.9")

    def test_baseline_restores_the_chunk_size(self):
        self.under("baseline")
        path = Path(self.tmp.name) / "book.pdf"
        path.write_bytes(pdf_bytes([BODY * 3]))
        chunks = parse_pdf(path, system="dnd-5e", sourcebook="book",
                           chunk_size=300, chunk_overlap=30)
        self.assertEqual({c["chunker_version"] for c in chunks},
                         {chunker_version(CHUNK_SIZE, CHUNK_OVERLAP)})


class SameDocumentTest(DocumentsCase):
    INFO = {"parser_version": "pymupdf-1", "chunker_version": "c-1"}

    def test_the_same_manifest_is_not_reindexed(self):
        first = index.add_document(doc_chunks("a", "s" * 64), notebook="nb",
                                   info=self.INFO)
        build = self.manifest()["build"]
        encoded = len(self.encoded)
        again = index.add_document(doc_chunks("a", "s" * 64), notebook="nb",
                                   info=self.INFO)
        self.assertFalse(again.created)
        self.assertEqual(again.doc_id, first.doc_id)
        self.assertEqual(self.manifest()["build"], build)  # nothing written
        self.assertEqual(len(self.encoded), encoded)       # nothing encoded

    def test_a_changed_manifest_rebuilds_the_document_in_place(self):
        index.add_document(doc_chunks("a", "s" * 64), notebook="nb",
                           info=self.INFO)
        index.add_document(doc_chunks("b", "t" * 64), notebook="nb",
                           info=self.INFO)
        build = self.manifest()["build"]
        newer = {**self.INFO, "chunker_version": "c-2"}
        doc = index.add_document(doc_chunks("a", "s" * 64, n=5, word="shove"),
                                 notebook="nb", info=newer)
        self.assertTrue(doc.created)
        self.assertEqual(doc.chunks, 5)
        manifest = self.manifest()
        self.assertNotEqual(manifest["build"], build)  # one new build
        self.assertEqual(manifest["documents"]["a"]["chunker_version"], "c-2")
        self.assertEqual(sorted(manifest["documents"]), ["a", "b"])
        listed = {d.doc_id: d.chunks for d in index.list_documents("nb")}
        self.assertEqual(listed, {"a": 5, "b": 3})  # old rows of "a" are gone

    def test_a_document_without_versions_is_kept(self):
        index.add_document(doc_chunks("a", "s" * 64), notebook="nb")
        again = index.add_document(doc_chunks("a", "s" * 64), notebook="nb",
                                   info=self.INFO)
        self.assertFalse(again.created)  # pre-provenance: no mass reindex


if __name__ == "__main__":
    unittest.main()
