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

from basilisk import ingest, settings, store
from basilisk.settings import Settings

BODY = ("Grappling. When you want to grab a creature or wrestle with it, you "
        "can use the Attack action to make a special melee attack. ") * 5
BODY_RECT = pymupdf.Rect(50, 60, 550, 700)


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


if __name__ == "__main__":
    unittest.main()
