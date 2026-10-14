"""Unit tests for ragout.ingest pure helpers + parse_pdf resource safety."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragout import ingest
from ragout.ingest import _glue_headings, clean_block, clean_page_blocks


class CleanBlockTest(unittest.TestCase):
    def test_joins_wrapped_lines_with_space(self):
        self.assertEqual(clean_block("sneak\nattack"), "sneak attack")

    def test_glues_hyphenated_line_break(self):
        self.assertEqual(clean_block("sneak-\nattack"), "sneakattack")

    def test_strips_invisible_layout_chars_first(self):
        # \xa0 must become a space BEFORE newline-joining, else words fuse.
        self.assertEqual(clean_block("a\xa0b"), "a b")
        self.assertEqual(clean_block("a\u200bb"), "ab")

    def test_splits_bullet_list_onto_lines(self):
        out = clean_block("• a • b • c")
        self.assertEqual(out, "• a\n• b\n• c")


class CleanPageBlocksTest(unittest.TestCase):
    def test_drops_digit_only_blocks_keeps_text(self):
        page = MagicMock()
        page.get_text.return_value = [(0, 0, 0, 0, "32", 0, 0),
                                      (0, 0, 0, 0, "Fireball", 0, 0)]
        out = clean_page_blocks(page)
        self.assertNotIn("32", out)
        self.assertIn("Fireball", out)

    def test_joins_blocks_with_paragraph_boundary(self):
        page = MagicMock()
        page.get_text.return_value = [(0, 0, 0, 0, "Alpha", 0, 0),
                                      (0, 0, 0, 0, "Beta", 0, 0)]
        self.assertEqual(clean_page_blocks(page), "Alpha\n\nBeta")


class GlueHeadingsTest(unittest.TestCase):
    def test_heading_absorbs_body_into_one_block(self):
        glued = _glue_headings("Fireball\n\nBlast of flame. 8d6 fire.")
        self.assertEqual(glued, "Fireball\nBlast of flame. 8d6 fire.")

    def test_bullets_stop_absorption(self):
        glued = _glue_headings("Races\n\n• dwarf\n• elf")
        self.assertIn("• dwarf", glued)
        self.assertTrue(glued.startswith("Races"))

    def test_body_paragraphs_pass_through(self):
        text = "Long rule text here with terminal dot.\n\nAnother rule here."
        self.assertEqual(_glue_headings(text), text)

    def test_empty_input_never_crashes(self):
        self.assertEqual(_glue_headings(""), "")
        self.assertEqual(_glue_headings("\n\n"), "")


class ParsePdfClosesDocTest(unittest.TestCase):
    def _fake_doc(self):
        def _fake_page(n):
            page = MagicMock()
            page.number = n

            def _get_text(*args):
                if args and args[0] == "blocks":
                    return [(0, 0, 0, 0, "Rule text " + "x" * 120, 0, 0)]
                return "Rule text " + "x" * 120

            page.get_text.side_effect = _get_text
            return page

        doc = MagicMock()
        doc.load_page.side_effect = _fake_page
        doc.__len__.return_value = 1
        return doc

    def test_doc_closed_on_success(self):
        doc = self._fake_doc()
        with patch.object(ingest.pymupdf, "open", return_value=doc), \
             patch("ragout.decide.scan_matter_boundaries", return_value={}), \
             patch.object(ingest, "chunk_text", return_value=["chunk"]):
            ingest.parse_pdf("dummy.pdf", system="dnd-5e", sourcebook="t")
        doc.close.assert_called_once_with()

    def test_doc_closed_on_exception(self):
        doc = self._fake_doc()
        with patch.object(ingest.pymupdf, "open", return_value=doc), \
             patch("ragout.decide.scan_matter_boundaries", return_value={}), \
             patch.object(ingest, "chunk_text", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                ingest.parse_pdf("dummy.pdf", system="dnd-5e", sourcebook="t")
        doc.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
