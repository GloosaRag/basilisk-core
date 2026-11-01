"""_parse_doc OCR routing with a fake engine: mixed PDFs, no model download.

Everything is built in memory with pymupdf; the fake engine records its calls
so text pages can be proven untouched and hidden OCR layers never re-OCRed.
"""

import unittest
from unittest import mock

import pymupdf

from basilisk import ingest, ocr
from basilisk.ingest import (
    EmptyDocumentError,
    ScannedPdfError,
    UnsupportedFormatError,
)

RULE = ("A creature that is grappled has its speed reduced to zero, and it "
        "can use its action to escape the grapple with an Athletics check. ")

SCAN_LINES = (
    ocr.OcrLine("Scanned rules page about grappling and shoving.",
                (0.0, 0.0, 10.0, 10.0)),
    ocr.OcrLine("A grappled creature has speed zero until it escapes.",
                (0.0, 12.0, 10.0, 22.0)),
    ocr.OcrLine("Escaping takes an action and an Athletics check.",
                (0.0, 24.0, 10.0, 34.0)),
)

# Same text with engine scores: high enough to pass the OCR quality gate.
SCORED_LINES = tuple(
    ocr.OcrLine(line.text, line.bbox, 0.93) for line in SCAN_LINES)
LOW_LINES = tuple(
    ocr.OcrLine(line.text, line.bbox, 0.50) for line in SCAN_LINES)


class FakeEngine:
    """One recognize() call per page; no model, no network."""

    engine_info = ("fake", "1.0")

    def __init__(self, lines=SCAN_LINES, error: Exception | None = None):
        self.lines = lines
        self.error = error
        self.frames: list[bytes] = []
        self.closed = False

    @property
    def calls(self) -> int:
        return len(self.frames)

    def recognize(self, frame: bytes) -> list[ocr.OcrLine]:
        self.frames.append(frame)
        if self.error is not None:
            raise self.error
        return list(self.lines)

    def close(self) -> None:
        self.closed = True


def _png_size(frame: bytes) -> tuple[int, int]:
    """Width/height from a PNG IHDR chunk; the engine sees that raster."""
    return (int.from_bytes(frame[16:20], "big"),
            int.from_bytes(frame[20:24], "big"))


def _add_image_page(doc, *, rotation: int = 0):
    page = doc.new_page(width=300, height=420)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 16, 16), False)
    pix.clear_with(128)
    page.insert_image(page.rect, pixmap=pix)
    if rotation:
        page.set_rotation(rotation)
    return page


def mixed_pdf(*, text_pages: int = 1, images: int = 0, hidden: int = 0,
              rotation: int = 0) -> bytes:
    doc = pymupdf.open()
    for _ in range(text_pages):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), RULE * 4,
                            fontsize=9)
    for _ in range(images):
        _add_image_page(doc, rotation=rotation)
    for _ in range(hidden):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 750),
                            "Grappl1ng ru1es OM " * 8, fontsize=9,
                            render_mode=3)
    data = doc.tobytes()
    doc.close()
    return data


class MixedPdfRoutingTest(unittest.TestCase):
    def test_text_page_kept_and_only_image_page_ocred(self):
        data = mixed_pdf(text_pages=1, images=1)
        plain = ingest.ingest_document(data, domain="dnd-5e", doc_id="mix")
        engine = FakeEngine()
        res = ingest.ingest_document(data, domain="dnd-5e", doc_id="mix",
                                     ocr_engine=engine)
        self.assertEqual(engine.calls, 1)
        text_plain = [c["text"] for c in plain.chunks if c["page"] == 0]
        text_ocr = [c["text"] for c in res.chunks if c["page"] == 0]
        self.assertTrue(text_plain)
        self.assertEqual(text_ocr, text_plain)  # old path, byte for byte
        self.assertTrue(any(c["page"] == 1 for c in res.chunks))
        self.assertEqual({c["page"] for c in res.chunks}, {0, 1})
        self.assertTrue(all(c["ocr"] is False
                            for c in res.chunks if c["page"] == 0))
        for chunk in (c for c in res.chunks if c["page"] == 1):
            self.assertEqual(chunk["schema"], ingest.CHUNK_SCHEMA)
            self.assertEqual(chunk["bbox_convention"], ingest.BBOX_CONVENTION)
            self.assertEqual(chunk["char_end"] - chunk["char_start"],
                             len(chunk["text"]))
            self.assertTrue(chunk["bbox"])

    def test_ocred_image_page_is_tagged_content(self):
        # The matter scan reads an empty page and would tag it Blank; the
        # OCR text must be tagged on its own, or content-only paths drop it.
        data = mixed_pdf(text_pages=0, images=1)
        res = ingest.ingest_document(data, domain="dnd-5e", doc_id="scan1",
                                     ocr_engine=FakeEngine())
        self.assertTrue(res.chunks)
        self.assertEqual({c["page_type"] for c in res.chunks}, {"Content"})

    def test_hidden_ocr_layer_is_not_re_ocred_and_not_duplicated(self):
        data = mixed_pdf(text_pages=1, hidden=1)
        plain = ingest.ingest_document(data, domain="dnd-5e", doc_id="hid")
        engine = FakeEngine()
        res = ingest.ingest_document(data, domain="dnd-5e", doc_id="hid",
                                     ocr_engine=engine)
        self.assertEqual(engine.calls, 0)
        self.assertEqual([c["text"] for c in res.chunks],
                         [c["text"] for c in plain.chunks])
        joined_plain = "".join(c["text"] for c in plain.chunks)
        joined_ocr = "".join(c["text"] for c in res.chunks)
        self.assertIn("Grappl1ng", joined_ocr)
        self.assertEqual(joined_ocr.count("Grappl1ng"),
                         joined_plain.count("Grappl1ng"))
        self.assertTrue(all(c["ocr"] is False for c in res.chunks))

    def test_rotated_page_bbox_lands_in_page_rect(self):
        data = mixed_pdf(images=1, rotation=90)
        res = ingest.ingest_document(data, domain="dnd-5e", doc_id="rot",
                                     ocr_engine=FakeEngine())
        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            rect = doc[0].rect
        finally:
            doc.close()
        self.assertTrue(res.chunks)
        for chunk in res.chunks:
            self.assertTrue(chunk["bbox"])
            for x0, y0, x1, y1 in chunk["bbox"]:
                self.assertGreaterEqual(x0, -0.5)
                self.assertGreaterEqual(y0, -0.5)
                self.assertLessEqual(x1, rect.width + 0.5)
                self.assertLessEqual(y1, rect.height + 0.5)


class OcrProvenanceTest(unittest.TestCase):
    """OCR chunks carry the engine, version, scores and quality (T02)."""

    def _scan(self, lines):
        return ingest.ingest_document(
            mixed_pdf(text_pages=0, images=1), domain="dnd-5e",
            doc_id="prov", ocr_engine=FakeEngine(lines=lines))

    def test_high_scores_carry_every_ocr_field(self):
        res = self._scan(SCORED_LINES)
        self.assertEqual((res.ocr_pages, res.ocr_low_quality_pages), (1, 0))
        self.assertNotIn("OCR_LOW_QUALITY", res.warnings)
        self.assertTrue(res.chunks)
        for chunk in res.chunks:
            self.assertIs(chunk["ocr"], True)
            self.assertEqual(chunk["ocr_engine"], "fake")
            self.assertEqual(chunk["ocr_engine_version"], "1.0")
            self.assertIsNotNone(chunk["ocr_confidence"])
            self.assertEqual(chunk["ocr_quality"], "high")
            self.assertEqual(chunk["ocr_lines"], 3)
            self.assertEqual(chunk["ocr_lang"], ocr.OCR_LANG)

    def test_low_scores_add_one_warning_and_count_the_page(self):
        res = self._scan(LOW_LINES)
        self.assertEqual((res.ocr_pages, res.ocr_low_quality_pages), (1, 1))
        self.assertIn("OCR_LOW_QUALITY", res.warnings)
        self.assertEqual({c["ocr_quality"] for c in res.chunks}, {"low"})

    def test_no_scores_leave_confidence_and_quality_none(self):
        res = self._scan(SCAN_LINES)
        self.assertEqual((res.ocr_pages, res.ocr_low_quality_pages), (1, 0))
        for chunk in res.chunks:
            self.assertIsNone(chunk["ocr_confidence"])
            self.assertIsNone(chunk["ocr_quality"])
            self.assertEqual(chunk["ocr"], True)

    def test_text_page_is_not_ocr(self):
        res = ingest.ingest_document(
            mixed_pdf(text_pages=1, images=1), domain="dnd-5e",
            doc_id="plain", ocr_engine=FakeEngine(lines=SCORED_LINES))
        text_chunks = [c for c in res.chunks if c["page"] == 0]
        self.assertTrue(text_chunks)
        for chunk in text_chunks:
            self.assertIs(chunk["ocr"], False)
            self.assertNotIn("ocr_engine", chunk)


class OcrRenderBudgetTest(unittest.TestCase):
    """Explicit budgets reach rendering; no hidden settings read."""

    def _frame_size(self, **kwargs) -> tuple[int, int]:
        engine = FakeEngine()
        ingest.ingest_document(mixed_pdf(images=1), domain="dnd-5e",
                               doc_id="render", ocr_engine=engine, **kwargs)
        self.assertEqual(engine.calls, 1)
        return _png_size(engine.frames[0])

    def test_explicit_dpi_controls_rasterization(self):
        # The image page is 300x420 pt, so 1 px/pt at 72 dpi.
        self.assertEqual(self._frame_size(ocr_dpi=72), (300, 420))
        self.assertEqual(self._frame_size(ocr_dpi=144), (600, 840))

    def test_explicit_max_pixels_downscales_a_huge_page(self):
        default = self._frame_size(ocr_dpi=300, ocr_max_pixels=20_000_000)
        capped = self._frame_size(ocr_dpi=300, ocr_max_pixels=10_000)
        # PyMuPDF rounds the raster up a pixel or two past the cap.
        self.assertLessEqual(capped[0] * capped[1], 10_500)
        self.assertLess(capped[0] * capped[1], default[0] * default[1])

    def test_explicit_budgets_never_read_the_settings(self):
        with mock.patch("basilisk.settings.get_settings",
                        side_effect=AssertionError("settings read")):
            self.assertEqual(
                self._frame_size(ocr_dpi=72, ocr_max_pixels=10_000_000,
                                 ocr_max_pages=1), (300, 420))


class OcrBudgetTest(unittest.TestCase):
    def test_page_cap_stops_ocr_with_one_warning(self):
        data = mixed_pdf(images=2)
        engine = FakeEngine()
        with self.assertLogs("basilisk.ingest", level="WARNING") as logs:
            res = ingest.ingest_document(
                data, domain="dnd-5e", doc_id="budget",
                ocr_engine=engine, ocr_max_pages=1)
        self.assertEqual(engine.calls, 1)
        self.assertIn("OCR_PAGE_BUDGET", res.warnings)
        self.assertEqual(
            sum("budget" in line for line in logs.output), 1)

    def test_strict_budget_refuses_the_whole_document(self):
        data = mixed_pdf(images=2)
        engine = FakeEngine()
        with self.assertRaises(ocr.OcrBudgetExceeded) as cm:
            ingest.ingest_document(
                data, domain="dnd-5e", doc_id="strict",
                ocr_engine=engine, ocr_max_pages=1,
                strict_ocr_budget=True)
        self.assertIn("OCR page budget (1) exceeded", str(cm.exception))
        self.assertEqual(engine.calls, 1)


class MalformedPdfTest(unittest.TestCase):
    """Damaged or locked bytes fail cleanly; a bad page never kills the rest."""

    def test_truncated_random_and_encrypted_pdfs_are_refused(self):
        valid = mixed_pdf(text_pages=1)
        doc = pymupdf.open()
        try:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), RULE * 4,
                                fontsize=9)
            locked = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                                 user_pw="secret", owner_pw="secret")
        finally:
            doc.close()
        cases = {
            "truncated": valid[:len(valid) // 2],
            "random": bytes(range(256)) * 4,
            "encrypted": locked,
        }
        for name, data in cases.items():
            with self.subTest(name=name), self.assertRaises(
                    (UnsupportedFormatError, EmptyDocumentError)):
                ingest.ingest_document(data, domain="dnd-5e", doc_id="bad")

    def test_corrupt_image_page_keeps_text_pages(self):
        data = mixed_pdf(text_pages=2, images=1)
        engine = FakeEngine(error=ocr.OcrError("corrupt image"))
        with self.assertLogs("basilisk.ingest", level="WARNING"):
            res = ingest.ingest_document(data, domain="dnd-5e",
                                         doc_id="corrupt", ocr_engine=engine)
        self.assertEqual(engine.calls, 1)
        self.assertEqual({c["page"] for c in res.chunks}, {0, 1})


class IdempotentRetryTest(unittest.TestCase):
    def test_repeat_ingest_keeps_chunk_ids_and_ocr_counters(self):
        data = mixed_pdf(text_pages=1, images=2)
        engine = FakeEngine()
        first = ingest.ingest_document(data, domain="dnd-5e", doc_id="idem",
                                       ocr_engine=engine)
        second = ingest.ingest_document(data, domain="dnd-5e", doc_id="idem",
                                        ocr_engine=engine)
        self.assertEqual([c["chunk_id"] for c in first.chunks],
                         [c["chunk_id"] for c in second.chunks])
        self.assertEqual((first.ocr_pages, first.ocr_low_quality_pages),
                         (second.ocr_pages, second.ocr_low_quality_pages))
        self.assertEqual((first.ocr_pages, first.ocr_low_quality_pages), (2, 0))


class OcrDegradeTest(unittest.TestCase):
    def _mixed(self):
        return mixed_pdf(text_pages=2, images=2)  # scanned share == 0.5

    def test_timeout_keeps_text_pages_and_tries_next_page(self):
        engine = FakeEngine(error=ocr.OcrTimeout("slow"))
        with self.assertLogs("basilisk.ingest", level="WARNING") as logs:
            res = ingest.ingest_document(self._mixed(), domain="dnd-5e",
                                         doc_id="to", ocr_engine=engine)
        self.assertEqual(engine.calls, 2)
        self.assertEqual({c["page"] for c in res.chunks}, {0, 1})
        self.assertIn("PARTLY_SCANNED", res.warnings)
        # One warning per failed page, each naming the exception type.
        self.assertEqual(sum("OcrTimeout" in line for line in logs.output), 2)

    def test_unexpected_error_does_not_abort_text_pages(self):
        engine = FakeEngine(error=RuntimeError("boom"))
        with self.assertLogs("basilisk.ingest", level="WARNING") as logs:
            res = ingest.ingest_document(self._mixed(), domain="dnd-5e",
                                         doc_id="boom", ocr_engine=engine)
        self.assertEqual(engine.calls, 2)
        self.assertEqual({c["page"] for c in res.chunks}, {0, 1})
        self.assertEqual(sum("RuntimeError" in line for line in logs.output), 2)

    def test_unavailable_stops_trying_but_keeps_text_pages(self):
        engine = FakeEngine(error=ocr.OcrUnavailable("no models"))
        res = ingest.ingest_document(self._mixed(), domain="dnd-5e",
                                     doc_id="na", ocr_engine=engine)
        self.assertEqual(engine.calls, 1)  # stopped after the first failure
        self.assertEqual({c["page"] for c in res.chunks}, {0, 1})

    def test_empty_ocr_reply_does_not_suppress_the_refusal(self):
        data = mixed_pdf(text_pages=1, images=2)  # scanned share > 0.5
        with self.assertRaises(ScannedPdfError):
            ingest.ingest_document(data, domain="dnd-5e", doc_id="empty",
                                   ocr_engine=FakeEngine(lines=[]))

    def test_partial_ocr_success_keeps_the_pages_it_read(self):
        class FailsOnThird(FakeEngine):
            def recognize(self, frame):
                self.frames.append(frame)
                if len(self.frames) == 3:
                    raise ocr.OcrTimeout("slow")
                return list(self.lines)

        data = mixed_pdf(images=3)  # every non-blank page is an image
        engine = FailsOnThird()
        res = ingest.ingest_document(data, domain="dnd-5e", doc_id="part",
                                     ocr_engine=engine)
        self.assertEqual(engine.calls, 3)
        self.assertEqual({c["page"] for c in res.chunks}, {0, 1, 2})
        self.assertIn("PARTLY_SCANNED", res.warnings)

    def test_dead_engine_on_a_mostly_scanned_pdf_still_refuses(self):
        data = mixed_pdf(text_pages=1, images=2)  # scanned share > 0.5
        engine = FakeEngine(error=ocr.OcrUnavailable("no models"))
        with self.assertRaises(ScannedPdfError):
            ingest.ingest_document(data, domain="dnd-5e", doc_id="dead",
                                   ocr_engine=engine)


class NoEngineTest(unittest.TestCase):
    def test_mostly_scanned_still_raises_without_an_engine(self):
        data = mixed_pdf(text_pages=1, images=2)
        with self.assertRaises(ScannedPdfError):
            ingest.ingest_document(data, domain="dnd-5e", doc_id="scan")

    def test_mostly_hidden_ocr_still_requires_allow_scanned(self):
        data = mixed_pdf(text_pages=1, hidden=2)
        engine = FakeEngine()
        with self.assertRaises(ScannedPdfError):
            ingest.ingest_document(data, domain="dnd-5e", doc_id="hid2",
                                   ocr_engine=engine)
        self.assertEqual(engine.calls, 0)
        res = ingest.ingest_document(data, domain="dnd-5e", doc_id="hid2",
                                     ocr_engine=engine, allow_scanned=True)
        self.assertEqual(engine.calls, 0)
        self.assertIn("PARTLY_SCANNED", res.warnings)


class CliOcrEngineTest(unittest.TestCase):
    """main() builds the default engine and closes it, refused scans too."""

    def test_cli_passes_and_closes_the_default_engine(self):
        engine = FakeEngine()
        with mock.patch("basilisk.ocr.build_default_ocr_engine",
                        return_value=engine) as build, \
                mock.patch.object(ingest, "parse_pdf",
                                  return_value=[]) as parse, \
                mock.patch.object(ingest, "save_jsonl"):
            ingest.main(["book.pdf", "--source-id", "book"])
        build.assert_called_once()
        self.assertIs(parse.call_args.kwargs["ocr_engine"], engine)
        self.assertTrue(engine.closed)

    def test_cli_refused_scan_still_exits_and_closes_the_engine(self):
        engine = FakeEngine()
        with mock.patch("basilisk.ocr.build_default_ocr_engine",
                        return_value=engine), \
                mock.patch.object(ingest, "parse_pdf",
                                  side_effect=ScannedPdfError("mostly "
                                                              "scans")), \
                self.assertRaises(SystemExit) as cm:
            ingest.main(["book.pdf", "--source-id", "book"])
        self.assertIn("ingest refused: mostly scans", str(cm.exception))
        self.assertTrue(engine.closed)


if __name__ == "__main__":
    unittest.main()
