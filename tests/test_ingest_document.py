"""ingest_document: one upload -> chunks, as a library call (TZ A2.1).

Real PDFs built with pymupdf in memory; no files written by the code
under test, no Jev, no models.
"""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

from basilisk import cancel, ingest
from basilisk.cancel import CancelToken, OperationCancelled
from basilisk.ingest import EmptyDocumentError, ScannedPdfError, UnsupportedFormatError

RULE = ("A creature that is grappled has its speed reduced to zero, and it "
        "can use its action to escape the grapple with an Athletics check. ")


def pdf_bytes(pages: list[str], *, ocr: tuple[int, ...] = (),
              password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for i, text in enumerate(pages):
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=9,
                                render_mode=3 if i in ocr else 0)
    kw = {}
    if password:
        kw = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": password,
              "owner_pw": password}
    data = doc.tobytes(**kw)
    doc.close()
    return data


class IngestDocumentTest(unittest.TestCase):
    def test_bytes_become_schema_2_chunks_of_one_document(self):
        data = pdf_bytes([RULE * 4, RULE * 4])
        res = ingest.ingest_document(data, domain="dnd-5e", doc_id="up-1",
                                     title="My notes.pdf")
        sha = hashlib.sha256(data).hexdigest()
        self.assertEqual((res.doc_id, res.sha256, res.title, res.pages),
                         ("up-1", sha, "My notes.pdf", 2))
        self.assertEqual(res.warnings, ())
        self.assertTrue(res.chunks)
        for c in res.chunks:
            self.assertEqual((c["sourcebook"], c["doc_id"], c["doc_sha256"],
                              c["system"], c["title"]),
                             ("up-1", "up-1", sha, "dnd-5e", "My notes.pdf"))
            self.assertTrue(c["chunk_id"].startswith("up-1-p"))

    def test_provenance_comes_from_the_adapter(self):
        res = ingest.ingest_document(pdf_bytes([RULE * 4]), domain="dnd-5e",
                                     doc_id="up-1")
        self.assertEqual(res.source_version, res.sha256)
        self.assertEqual(res.parser_version, ingest.PARSER_VERSION)
        self.assertEqual(res.chunker_version, "chars-800-120")
        self.assertIsNone(res.edition)
        for c in res.chunks:
            self.assertIsNone(c["edition"])

    def test_a_path_gives_the_same_result_as_its_bytes(self):
        data = pdf_bytes([RULE * 4])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "renamed.bin"
            path.write_bytes(data)
            from_path = ingest.ingest_document(path, domain="dnd-5e", doc_id="up-1")
        from_bytes = ingest.ingest_document(data, domain="dnd-5e", doc_id="up-1")
        self.assertEqual(from_path, from_bytes)
        self.assertEqual(from_path.title, "up-1")  # no title -> the id

    def test_format_is_judged_by_the_bytes(self):
        for bad in (b"PK\x03\x04 docx", b"", b"plain text"):
            with self.subTest(bad=bad[:8]), self.assertRaises(UnsupportedFormatError):
                ingest.ingest_document(bad, domain="dnd-5e", doc_id="up-1")

    def test_damaged_and_password_protected_pdfs_are_refused(self):
        damaged = b"%PDF-1.7\n" + b"\x00garbage" * 50
        locked = pdf_bytes([RULE * 4], password="secret")
        for bad in (damaged, locked):
            with self.assertRaises(UnsupportedFormatError):
                ingest.ingest_document(bad, domain="dnd-5e", doc_id="up-1")

    def test_no_text_is_an_explicit_error(self):
        with self.assertRaises(EmptyDocumentError):
            ingest.ingest_document(pdf_bytes(["", "short"]), domain="dnd-5e",
                                   doc_id="up-1")

    def test_mostly_scanned_is_refused_unless_allowed(self):
        data = pdf_bytes([RULE * 4] * 3, ocr=(0, 1))
        with self.assertRaises(ScannedPdfError):
            ingest.ingest_document(data, domain="dnd-5e", doc_id="up-1")
        res = ingest.ingest_document(data, domain="dnd-5e", doc_id="up-1",
                                     allow_scanned=True)
        self.assertIn("PARTLY_SCANNED", res.warnings)

    def test_mostly_empty_pages_are_reported(self):
        res = ingest.ingest_document(pdf_bytes([RULE * 4, "", "", ""]),
                                     domain="dnd-5e", doc_id="up-1")
        self.assertEqual(res.warnings, ("FEW_TEXT_PAGES",))

    def test_bad_doc_id_and_domain_fail_before_parsing(self):
        with mock.patch.object(ingest.pymupdf, "open") as opened:
            for doc_id in ("", "Up-1", "../x", "a b"):
                with self.subTest(doc_id=doc_id), self.assertRaises(ValueError):
                    ingest.ingest_document(b"%PDF-", domain="dnd-5e", doc_id=doc_id)
            with self.assertRaises(ValueError):
                ingest.ingest_document(b"%PDF-", domain="no-such", doc_id="up-1")
            opened.assert_not_called()

    def test_upload_never_calls_the_jev_matter_judge(self):
        with mock.patch.object(ingest, "_judge_matter") as judge:
            ingest.ingest_document(pdf_bytes([RULE * 4]), domain="dnd-5e",
                                   doc_id="up-1")
        judge.assert_not_called()

    def test_cancellation_stops_between_pages(self):
        token = CancelToken()
        token.cancel()
        with cancel.scope(token), self.assertRaises(OperationCancelled):
            ingest.ingest_document(pdf_bytes([RULE * 4] * 3), domain="dnd-5e",
                                   doc_id="up-1")


if __name__ == "__main__":
    unittest.main()
