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
from ragout.ingest import (_glue_headings, clean_block, clean_page_blocks,
                           heuristic_matter, heuristic_page_type, hyphen_vocab,
                           running_line_keys)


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

    def test_word_hyphen_run_mid_line_becomes_one_hyphen(self):
        # SRD 5.1 exports compound hyphens as '-\xad\u2010\u2011'.
        self.assertEqual(clean_block("close-\xad\u2010\u2011quarters"),
                         "close-quarters")

    def test_word_hyphen_run_at_line_break_keeps_hyphen_no_space(self):
        self.assertEqual(clean_block("self-\xad\u2010\u2011\t\r \xa0\nexpression"),
                         "self-expression")

    def test_hyphen_chain_resolves_every_link(self):
        run = "-\xad\u2010\u2011"
        self.assertEqual(clean_block(f"hand{run}to{run}hand"), "hand-to-hand")

    def test_hyphen_run_after_punctuation_becomes_one_hyphen(self):
        self.assertEqual(clean_block("will-o\u2019-\xad\u2010wisp"), "will-o\u2019-wisp")
        self.assertEqual(clean_block("a 90-\xad\u2010"), "a 90-")

    def test_soft_hyphen_at_line_break_glues(self):
        self.assertEqual(clean_block("обла\xad\nдают"), "обладают")

    def test_keep_hyphen_predicate_saves_compound_at_break(self):
        keep = hyphen_vocab(["a resource-constrained party"])
        self.assertEqual(clean_block("resource-\nconstrained", keep),
                         "resource-constrained")
        # Unseen pair still glues (typesetter hyphenation).
        self.assertEqual(clean_block("sneak-\nattack", keep), "sneakattack")


class HyphenVocabTest(unittest.TestCase):
    def test_learns_mid_line_pairs_only(self):
        keep = hyphen_vocab(["two-handed sword", "line ends with-\nbreak"])
        self.assertTrue(keep("two", "handed"))
        self.assertTrue(keep("Two", "Handed"))
        self.assertFalse(keep("with", "break"))


class HeuristicMatterTest(unittest.TestCase):
    RULES = "Grappling When you want to grab a creature, make a check. " * 50

    def test_legal_page_is_title(self):
        text = ("Legal Information\nThe System Reference Document 5.1 is provided "
                "under the terms of the Creative Commons Attribution 4.0 License. " * 3)
        self.assertEqual(heuristic_page_type(text), "Title")

    def test_blank_placeholder(self):
        self.assertEqual(heuristic_page_type("(This page intentionally left blank)"),
                         "Blank")

    def test_toc_lines_with_page_numbers(self):
        toc = "\n".join(f"Chapter {i} ........ {i * 10}" for i in range(1, 12))
        self.assertEqual(heuristic_page_type(toc), "TOC")

    def test_index_lines(self):
        idx = "\n".join(f"Term{i}, {i}, {i + 40}" for i in range(20))
        self.assertEqual(heuristic_page_type(idx), "Index")

    def test_long_rules_page_citing_copyright_stays_content(self):
        self.assertEqual(heuristic_page_type(self.RULES + " copyright"), "Content")

    def test_scan_stops_at_first_content_from_both_ends(self):
        pages = ["Legal Information. Creative Commons license text. " * 3,
                 self.RULES, "Legal Information. Creative Commons. " * 3,
                 self.RULES, "x"]
        out = heuristic_matter(lambda n: pages[n], len(pages))
        self.assertEqual(out[0]["page_type"], "Title")
        self.assertEqual(out[1]["page_type"], "Content")
        self.assertNotIn(2, out)  # middle page never judged
        self.assertEqual(out[4]["page_type"], "Blank")
        self.assertEqual(out[3]["page_type"], "Content")


class TextLayerTest(unittest.TestCase):
    """Real tiny PDFs built in memory (pymupdf), no files on disk."""

    @staticmethod
    def _pdf(kinds):
        import pymupdf
        doc = pymupdf.open()
        for kind in kinds:
            page = doc.new_page()
            if kind == "text":
                page.insert_text((72, 72), "Grappling rules text " * 5)
            elif kind == "ocr":
                page.insert_text((72, 72), "Grappl1ng ru1es OM " * 5, render_mode=3)
        return pymupdf.open("pdf", doc.tobytes())

    def test_page_kinds(self):
        doc = self._pdf(["text", "ocr", "blank"])
        self.assertEqual([ingest.page_text_kind(p) for p in doc],
                         ["text", "ocr", "empty"])

    def test_scanned_share_ignores_blank_pages(self):
        self.assertEqual(ingest.scanned_share(["text", "ocr", "empty"]), 0.5)
        self.assertEqual(ingest.scanned_share(["empty"]), 0.0)

    def test_mostly_ocr_pdf_is_refused(self):
        doc = self._pdf(["ocr", "ocr", "text"])
        with self.assertRaises(ingest.ScannedPdfError):
            ingest._check_text_layer(doc, allow_scanned=False)

    def test_allow_scanned_overrides(self):
        doc = self._pdf(["ocr", "ocr", "text"])
        ingest._check_text_layer(doc, allow_scanned=True)  # no raise

    def test_native_pdf_passes(self):
        ingest._check_text_layer(self._pdf(["text", "text", "ocr"]), False)


class RunningLineKeysTest(unittest.TestCase):
    H = 800.0

    def _page(self, n, body="Rule text"):
        footer = (380, 750, 570, 763, f"System Reference Document 5.1\n{n}", 0, 0)
        return (self.H, [(50, 300, 500, 320, body, 0, 0), footer])

    def test_footer_repeating_in_margin_is_found(self):
        keys = running_line_keys([self._page(n) for n in range(10)])
        self.assertEqual(keys, {"system reference document #.# #"})

    def test_body_repeats_outside_margin_are_kept(self):
        pages = [self._page(n, body="Actions") for n in range(10)]
        self.assertNotIn("actions", running_line_keys(pages))

    def test_one_off_margin_line_is_kept(self):
        pages = [self._page(n) for n in range(10)]
        pages[0][1].append((50, 10, 300, 30, "Chapter 1: Races", 0, 0))
        self.assertNotIn("chapter #: races", running_line_keys(pages))

    def test_tiny_book_needs_min_pages(self):
        self.assertEqual(running_line_keys([self._page(n) for n in range(2)]),
                         frozenset())


class CleanPageBlocksTest(unittest.TestCase):
    def test_drops_digit_only_blocks_keeps_text(self):
        page = MagicMock()
        page.get_text.return_value = [(0, 0, 0, 0, "32", 0, 0),
                                      (0, 0, 0, 0, "Fireball", 0, 0)]
        out = clean_page_blocks(page)
        self.assertNotIn("32", out)
        self.assertIn("Fireball", out)

    def test_drops_running_header_keys(self):
        page = MagicMock()
        page.get_text.return_value = [(0, 0, 0, 0, "System Reference Document 5.1\n7", 0, 0),
                                      (0, 0, 0, 0, "Fireball", 0, 0)]
        out = clean_page_blocks(page, frozenset({"system reference document #.# #"}))
        self.assertEqual(out, "Fireball")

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

    def test_layout_pass_failure_still_ingests(self):
        # MagicMock page.rect.height breaks the margin math -> fail-safe path.
        doc = self._fake_doc()
        with patch.object(ingest.pymupdf, "open", return_value=doc), \
             patch("ragout.decide.scan_matter_boundaries", return_value={}):
            chunks = ingest.parse_pdf("dummy.pdf", system="dnd-5e", sourcebook="t")
        self.assertTrue(chunks)
        self.assertTrue(chunks[0]["text"].startswith("Rule text"))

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
