"""Chunk schema 3 (TZ C5.1, C4.2): stable ids, page labels, offsets, bbox,
provenance (section_path, versions, edition).

Real PDFs built with PyMuPDF in a temp dir; no models, no network.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf

from basilisk import citations, ingest, settings, store
from basilisk.settings import Settings

BODY = ("Grappling. When you want to grab a creature or wrestle with it, you "
        "can use the Attack action to make a special melee attack. ") * 5
BODY_RECT = pymupdf.Rect(50, 60, 550, 700)
GEOMETRY_TEXT_RECT = pymupdf.Rect(50, 85, 350, 190)


def make_pdf(path: Path, pages: list[str], *, printed: list[str | None] | None = None,
             labels: dict | None = None) -> Path:
    doc = pymupdf.open()
    for i, text in enumerate(pages):
        page = doc.new_page()
        page.insert_textbox(BODY_RECT, text, fontsize=9)
        if printed and printed[i]:
            page.insert_text((300, page.rect.height - 20), printed[i], fontsize=8)
    if labels:
        doc.set_page_labels([labels])
    doc.save(path)
    doc.close()
    return path


def make_geometry_pdf(path: Path, text: str, *, rotation: int = 0,
                      crop: tuple[float, float, float, float] | None = None
                      ) -> Path:
    """One 400x600 page with text near (50,100), then crop and/or rotate.

    Crop is set after the text and rotation last, so the saved page shows
    exactly the frame page.rect reports.
    """
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=400, height=600)
        page.insert_textbox(GEOMETRY_TEXT_RECT, text, fontsize=9)
        if crop is not None:
            page.set_cropbox(pymupdf.Rect(*crop))
        if rotation:
            page.set_rotation(rotation)
        doc.save(path)
    finally:
        doc.close()
    return path


def v1_texts(path: Path) -> list[str]:
    """Chunk texts the way parse_pdf produced them before schema 2."""
    doc = pymupdf.open(path)
    drop, keep = ingest._book_layout(doc)
    out = []
    for n in range(len(doc)):
        text = ingest.clean_page_blocks(doc.load_page(n), drop, keep)
        if len(text) >= 100:
            out.extend(ingest.chunk_text(text))
    doc.close()
    return out


class SchemaTwoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def parse(self, path):
        return ingest.parse_pdf(path, system="dnd-5e", sourcebook="book")

    def test_texts_are_unchanged_from_schema_1(self):
        pdf = make_pdf(self.dir / "a.pdf", [BODY, BODY + " Second page.", BODY * 3])
        chunks = self.parse(pdf)
        self.assertEqual([c["text"] for c in chunks], v1_texts(pdf))
        self.assertTrue(all(c["schema"] == 3 for c in chunks))

    def test_schema_3_chunks_carry_provenance(self):
        pdf = make_pdf(self.dir / "a.pdf", [BODY])
        chunks = self.parse(pdf)
        sha = ingest.file_sha256(pdf)
        self.assertTrue(chunks)
        for c in chunks:
            self.assertEqual(c["schema"], 3)
            self.assertEqual(c["section_path"], [])
            self.assertEqual(c["bbox_convention"], "pdf_points_top_left")
            self.assertEqual(c["source_version"], sha)
            self.assertEqual(c["source_version"], c["doc_sha256"])
            self.assertEqual(c["parser_version"], ingest.PARSER_VERSION)
            self.assertEqual(c["chunker_version"], "chars-800-120")
            self.assertIsNone(c["edition"])
            self.assertIs(c["ocr"], False)  # a text page is never OCR

    def test_section_path_and_edition_do_not_move_text_or_offsets(self):
        blocks = [ingest.PageBlock(BODY, (50, 60, 550, 200))]
        kw = dict(doc_id="book", doc_sha256="h" * 64, label="2",
                  chunk_size=800, chunk_overlap=120)
        plain = ingest.page_chunks(BODY, blocks, page_index=1, **kw)
        tagged = ingest.page_chunks(
            BODY, blocks, page_index=1,
            section_path=["Chapter 4", "Fireball"], edition="2014", **kw)
        self.assertEqual(
            [(c["text"], c["char_start"], c["char_end"]) for c in plain],
            [(c["text"], c["char_start"], c["char_end"]) for c in tagged])
        self.assertEqual([c["chunk_id"] for c in plain],
                         [c["chunk_id"] for c in tagged])
        self.assertEqual(tagged[0]["section_path"], ["Chapter 4", "Fireball"])
        self.assertEqual(tagged[0]["edition"], "2014")

    def test_ids_are_stable_and_offsets_point_at_the_text(self):
        pdf = make_pdf(self.dir / "a.pdf", [BODY * 3, BODY])
        first, second = self.parse(pdf), self.parse(pdf)
        self.assertEqual([c["chunk_id"] for c in first], [c["chunk_id"] for c in second])
        self.assertEqual(len({c["chunk_id"] for c in first}), len(first))
        doc = pymupdf.open(pdf)
        drop, keep = ingest._book_layout(doc)
        for c in first:
            blocks, _ = ingest.page_blocks(doc.load_page(c["page_index"]), drop, keep)
            glued = ingest._glue_headings("\n\n".join(b.text for b in blocks))
            self.assertEqual(glued[c["char_start"]:c["char_end"]], c["text"])
        doc.close()

    def test_a_page_ids_do_not_depend_on_other_pages(self):
        blocks = [ingest.PageBlock(BODY, (50, 60, 550, 200))]
        kw = dict(doc_id="book", doc_sha256="h" * 64, label="2",
                  chunk_size=800, chunk_overlap=120)
        alone = ingest.page_chunks(BODY, blocks, page_index=1, **kw)
        # Page 0 re-chunked differently: page 1's ids are the same.
        ingest.page_chunks(BODY * 2, blocks, page_index=0, **kw)
        again = ingest.page_chunks(BODY, blocks, page_index=1, **kw)
        self.assertEqual([c["chunk_id"] for c in alone], [c["chunk_id"] for c in again])
        self.assertTrue(alone[0]["chunk_id"].startswith("book-p1-"))

    def test_bbox_covers_the_block_the_text_came_from(self):
        pdf = make_pdf(self.dir / "a.pdf", [BODY])
        (chunk, *_) = self.parse(pdf)
        rects = [pymupdf.Rect(b) for b in chunk["bbox"]]
        self.assertTrue(rects)
        self.assertTrue(any(r.intersects(BODY_RECT) for r in rects))

    def test_page_label_prefers_pdf_labels_then_the_printed_number(self):
        labelled = make_pdf(self.dir / "l.pdf", [BODY, BODY],
                            labels={"startpage": 0, "prefix": "", "style": "D",
                                    "firstpagenum": 17})
        self.assertEqual([c["page_label"] for c in self.parse(labelled)][-1], "18")
        printed = make_pdf(self.dir / "p.pdf", [BODY, BODY], printed=["17", "18"])
        chunks = self.parse(printed)
        self.assertEqual({c["page_index"]: c["page_label"] for c in chunks}, {0: "17", 1: "18"})
        self.assertNotIn("18", " ".join(c["text"] for c in chunks))  # still dropped from text
        plain = make_pdf(self.dir / "n.pdf", [BODY, BODY])
        self.assertEqual({c["page_label"] for c in self.parse(plain)}, {"1", "2"})


class DisplayedPageGeometryTest(unittest.TestCase):
    """bbox lives in page.rect's frame: displayed-page points after rotation
    and crop, not raw unrotated block coordinates."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def parse(self, path):
        return ingest.parse_pdf(path, system="dnd-5e", sourcebook="book")

    def bbox_rects(self, chunks):
        return [pymupdf.Rect(b) for c in chunks for b in c["bbox"]]

    def displayed_rect(self, path):
        doc = pymupdf.open(path)
        try:
            return doc.load_page(0).rect
        finally:
            doc.close()

    def test_rotated_page_bbox_is_in_displayed_coordinates(self):
        for rotation in (90, 180, 270):
            with self.subTest(rotation=rotation):
                pdf = make_geometry_pdf(self.dir / f"rot{rotation}.pdf",
                                        BODY[:300], rotation=rotation)
                doc = pymupdf.open(pdf)
                try:
                    page = doc.load_page(0)
                    displayed = page.rect
                    # The same one-line transform page_blocks applies to the
                    # text the builder inserted at GEOMETRY_TEXT_RECT.
                    expected = GEOMETRY_TEXT_RECT * page.rotation_matrix
                finally:
                    doc.close()
                rects = self.bbox_rects(self.parse(pdf))
                self.assertEqual((displayed.width, displayed.height),
                                 (600, 400) if rotation in (90, 270) else (400, 600))
                self.assertTrue(rects)
                self.assertTrue(displayed.contains(expected), (expected, displayed))
                # Sub-point slack for float noise in the rotation matrix.
                frame = pymupdf.Rect(expected.x0 - 0.1, expected.y0 - 0.1,
                                     expected.x1 + 0.1, expected.y1 + 0.1)
                for rect in rects:
                    self.assertTrue(displayed.contains(rect), (rotation, rect))
                    self.assertTrue(frame.contains(rect),
                                    (rotation, rect, expected))

    def test_cropped_page_bbox_is_crop_relative(self):
        # Crop-only behavior is locked by the rotation+crop case below.
        pdf = make_geometry_pdf(self.dir / "crop.pdf", BODY[:300],
                                crop=(50, 80, 350, 500))
        rects = self.bbox_rects(self.parse(pdf))
        displayed = self.displayed_rect(pdf)
        self.assertEqual((displayed.width, displayed.height), (300, 420))
        self.assertTrue(rects)
        for rect in rects:
            self.assertTrue(displayed.contains(rect), (rect, displayed))
        rect = rects[0]
        # Crop-relative (0, ~5), not page-absolute (50, ~85).
        self.assertAlmostEqual(rect.x0, 0.0, delta=1)
        self.assertAlmostEqual(rect.y0, 4.95, delta=1.5)
        self.assertLess(rect.x0, 10)
        self.assertLess(rect.y0, 20)

    def test_rotation_and_crop_use_the_displayed_frame(self):
        pdf = make_geometry_pdf(self.dir / "both.pdf", BODY[:300],
                                crop=(50, 80, 350, 500), rotation=90)
        rects = self.bbox_rects(self.parse(pdf))
        displayed = self.displayed_rect(pdf)
        self.assertEqual((displayed.width, displayed.height), (420, 300))
        self.assertTrue(rects)
        for rect in rects:
            self.assertTrue(displayed.contains(rect), (rect, displayed))
        rect = rects[0]
        # Rotated crop: crop-relative y=0 edge becomes the displayed y=0
        # edge, and the block sits on the rotated side (x0 > crop width).
        self.assertAlmostEqual(rect.y0, 0.0, delta=2)
        self.assertGreater(rect.x0, 300)

    def test_one_chunk_over_several_blocks_carries_each_bbox(self):
        pdf = self.dir / "blocks.pdf"
        page_rects = [pymupdf.Rect(50, 85, 350, 190),
                      pymupdf.Rect(50, 485, 350, 590)]
        texts = [
            ("The first block sits near the top of the page and explains a "
             "rule about grappling in combat. ") * 2,
            ("The second block sits near the bottom and describes movement "
             "through difficult terrain. ") * 2,
        ]
        doc = pymupdf.open()
        try:
            page = doc.new_page()
            for rect, text in zip(page_rects, texts, strict=True):
                page.insert_textbox(rect, text, fontsize=9)
            doc.save(pdf)
        finally:
            doc.close()

        chunks = self.parse(pdf)
        # Combined text is well under the 800-char chunk size: one chunk.
        self.assertEqual(len(chunks), 1)
        bboxes = [pymupdf.Rect(b) for b in chunks[0]["bbox"]]
        self.assertGreaterEqual(len(bboxes), 2)
        for source in page_rects:
            self.assertTrue(any(source.intersects(b) for b in bboxes),
                            (source, bboxes))


class PageLabelAndReeditTest(unittest.TestCase):
    """Citation labels come from the PDF/printed page, not the index; a new
    source revision gets fresh ids while old citations keep resolving."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def parse(self, path):
        return ingest.parse_pdf(path, system="dnd-5e", sourcebook="book")

    def labels(self, chunks):
        return {c["page_index"]: c["page_label"] for c in chunks}

    def test_roman_page_labels_are_the_citation_label(self):
        pdf = make_pdf(
            self.dir / "roman.pdf", [BODY, BODY, BODY],
            printed=["17", "18", "19"],
            labels={"startpage": 0, "prefix": "", "style": "r",
                    "firstpagenum": 1})
        chunks = self.parse(pdf)
        # The PDF label wins over the printed margin number.
        self.assertEqual(self.labels(chunks), {0: "i", 1: "ii", 2: "iii"})
        # page_index stays the 0-based PDF index, independent of the label.
        self.assertEqual(sorted({c["page_index"] for c in chunks}), [0, 1, 2])
        self.assertEqual({c["page"] for c in chunks}, {0, 1, 2})

    def test_printed_margin_numbers_offset_from_the_index(self):
        pdf = make_pdf(self.dir / "offset.pdf", [BODY, BODY, BODY],
                       printed=["17", "18", "19"])
        chunks = self.parse(pdf)
        self.assertEqual(self.labels(chunks), {0: "17", 1: "18", 2: "19"})
        text = " ".join(c["text"] for c in chunks)
        for number in ("17", "18", "19"):
            self.assertNotIn(number, text)

    def test_reedited_source_gets_new_ids_and_keeps_labels(self):
        old_pdf = make_pdf(self.dir / "old.pdf",
                           [BODY, BODY + " Old edition."], printed=["17", "18"])
        new_pdf = make_pdf(self.dir / "new.pdf",
                           [BODY + " Revised text.", BODY], printed=["17", "18"])
        old_chunks = self.parse(old_pdf)

        # Same doc_id, different bytes: every id belongs to one revision.
        self.assertEqual({c["doc_id"] for c in old_chunks}, {"book"})
        old_ids = {c["chunk_id"] for c in old_chunks}
        # Readers see the same printed page numbers.
        self.assertEqual(self.labels(old_chunks), {0: "17", 1: "18"})

        # A citation made against the old revision resolves to its old chunk.
        old = old_chunks[-1]
        old_passage = {
            "id": old["chunk_id"],
            "text": old["text"],
            "metadata": {"sourcebook": old["sourcebook"], "page": old["page"],
                         "page_label": old["page_label"], "bbox": old["bbox"]},
        }
        marker = f"[book, p.{old['page']}]"
        found, invalid = citations.resolve(marker, [old_passage])
        self.assertEqual(invalid, [])
        self.assertEqual(found[0].chunk_id, old["chunk_id"])
        self.assertEqual(found[0].page_label, "18")
        self.assertEqual(found[0].bbox,
                         [list(map(float, b)) for b in old["bbox"]])
        flat = " ".join(old["text"].split())
        self.assertTrue(found[0].quote)
        self.assertTrue(flat.startswith(found[0].quote.rstrip("…")))

        # The edited revision keeps the doc_id but gets disjoint ids...
        new_chunks = self.parse(new_pdf)
        self.assertEqual({c["doc_id"] for c in new_chunks}, {"book"})
        self.assertNotEqual(old_chunks[0]["doc_sha256"],
                            new_chunks[0]["doc_sha256"])
        self.assertFalse(old_ids & {c["chunk_id"] for c in new_chunks})
        self.assertEqual(self.labels(old_chunks), self.labels(new_chunks))

        # ...and the old citation still resolves identically.
        again, invalid = citations.resolve(marker, [old_passage])
        self.assertEqual(invalid, [])
        self.assertEqual(again, found)


class IndexKeepsSchemaTwoTest(unittest.TestCase):
    def test_rows_use_chunk_ids_and_keep_label_offsets_bbox(self):
        from basilisk import index

        with tempfile.TemporaryDirectory() as tmp:
            s = Settings(data_dir=Path(tmp) / "data")
            pdf = make_pdf(Path(tmp) / "a.pdf", [BODY, BODY], printed=["9", "10"])
            chunks = ingest.parse_pdf(pdf, system="dnd-5e", sourcebook="book")
            jsonl = s.data_dir / "processed" / "book.jsonl"
            ingest.save_jsonl(chunks, jsonl)

            def enc(texts):
                return np.ones((len(texts), 4), dtype=np.float32)

            with settings.override(s), \
                    mock.patch.object(index, "load_encoder", lambda name=None: (enc, enc)), \
                    mock.patch.object(index, "ensure_translation_packs", lambda m: {}):
                build = index.build_index([jsonl])
                rows = store.load_build(s.index_dir, build).rows
            store.clear_cache()
        self.assertEqual([r.id for r in rows], [c["chunk_id"] for c in chunks])
        meta = rows[-1].metadata
        self.assertEqual(meta["page_label"], "10")
        self.assertIn("bbox", meta)
        self.assertEqual(json.loads(json.dumps(meta["char_start"])), chunks[-1]["char_start"])
        self.assertEqual(meta["section_path"], [])
        self.assertEqual(meta["bbox_convention"], "pdf_points_top_left")
        self.assertEqual(meta["source_version"], chunks[-1]["doc_sha256"])
        self.assertEqual(meta["parser_version"], ingest.PARSER_VERSION)
        self.assertEqual(meta["chunker_version"], "chars-800-120")
        self.assertIsNone(meta["edition"])
        self.assertEqual(meta["language"], meta["lang"])
        self.assertEqual(meta["acl_scope"], "library")

    def test_row_metadata_reads_old_chunks_and_scopes_the_notebook(self):
        from basilisk import index

        old = {"system": "dnd-5e", "sourcebook": "old", "page": 3}
        meta = index._row_metadata(old, "en")
        self.assertEqual((meta["lang"], meta["language"]), ("en", "en"))
        self.assertEqual(meta["acl_scope"], "library")
        self.assertNotIn("section_path", meta)  # old chunks still load
        scoped = index._row_metadata(old, "en", "nb-1")
        self.assertEqual(scoped["acl_scope"], "notebook:nb-1")
        self.assertEqual(scoped["notebook"], "nb-1")

    def test_row_metadata_keeps_every_ocr_key(self):
        from basilisk import index

        chunk = {"system": "dnd-5e", "sourcebook": "scan", "page": 3,
                 "ocr": True, "ocr_engine": "rapidocr",
                 "ocr_engine_version": "1.2.3", "ocr_confidence": 0.55,
                 "ocr_quality": "low", "ocr_lines": 9, "ocr_lang": "eslav"}
        meta = index._row_metadata(chunk, "en")
        self.assertEqual(
            (meta["ocr"], meta["ocr_engine"], meta["ocr_engine_version"],
             meta["ocr_confidence"], meta["ocr_quality"], meta["ocr_lines"],
             meta["ocr_lang"]),
            (True, "rapidocr", "1.2.3", 0.55, "low", 9, "eslav"))


if __name__ == "__main__":
    unittest.main()
