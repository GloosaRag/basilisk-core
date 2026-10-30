"""Parser port (Master TZ v2 P02.M01.S02.T01): PyMuPDF stays the default,
Docling is chosen explicitly, and a Docling failure falls back to PyMuPDF
with the degradation recorded in the result's metadata.

No Docling and no model here: the Docling mapping runs on a fake
document of the same shape, and the fallback is what an install without
the `docling` extra does.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

from basilisk import docling_parser, settings
from basilisk.ingest import PARSER_VERSION, ingest_document
from basilisk.settings import Settings
from tests.test_ingest_document import pdf_bytes

BODY = ("Grappling. When you want to grab a creature or wrestle with it, "
        "you can use the Attack action to make a special melee attack. ") * 4


# ------------------------------------------------- a fake Docling document
@dataclass
class _Box:
    l: float  # noqa: E741  (Docling's names)
    t: float
    r: float
    b: float

    def to_top_left_origin(self, page_height: float) -> _Box:
        # Docling: origin bottom-left, y up; ours: top-left, y down.
        return _Box(self.l, page_height - self.t, self.r, page_height - self.b)


@dataclass
class _Prov:
    page_no: int  # 1-based, like Docling
    bbox: _Box


@dataclass
class _Text:
    label: str
    text: str
    prov: list[_Prov]


@dataclass
class _Cell:
    text: str


@dataclass
class _Grid:
    grid: list[list[_Cell]]


@dataclass
class _Table:
    data: _Grid
    prov: list[_Prov]
    label: str = "table"


@dataclass
class _Size:
    height: float


@dataclass
class _Page:
    size: _Size


@dataclass
class _Doc:
    items: list
    pages: dict = field(default_factory=lambda: {1: _Page(_Size(792.0)),
                                                 2: _Page(_Size(792.0))})

    def iterate_items(self):
        return ((item, 0) for item in self.items)


def _box(l: float, t: float) -> _Box:  # noqa: E741
    return _Box(l, t, l + 200, t - 20)


class DoclingMappingTest(unittest.TestCase):
    def test_items_become_cleaned_blocks_in_reading_order(self):
        doc = _Doc([
            _Text("section_header", "Grappling", [_Prov(1, _box(329, 354))]),
            _Text("text", "When\t\r \xa0you\t\r \xa0want to grab",
                  [_Prov(1, _box(329, 340))]),
            _Table(_Grid([[_Cell("Armor"), _Cell("Cost")],
                          [_Cell("Plate"), _Cell("1,500\t gp")],
                          [_Cell(""), _Cell("")]]),
                   [_Prov(2, _box(53, 125))]),
        ])
        pages = docling_parser.pages_of(doc)
        self.assertEqual(sorted(pages), [0, 1])  # 0-based like page_index
        self.assertEqual([b.text for b in pages[0]],
                         ["Grappling", "When you want to grab"])
        (table,) = pages[1]
        # One line per row, cells in order: rows stay contiguous.
        self.assertEqual(table.text, "Armor Cost\nPlate 1,500 gp")
        # Top-left origin, y down: Docling t=354 on a 792 pt page.
        self.assertEqual(pages[0][0].bbox, (329, 792 - 354, 529, 792 - 334))

    def test_items_without_a_page_or_text_are_skipped(self):
        doc = _Doc([
            _Text("text", "   ", [_Prov(1, _box(58, 700))]),
            _Text("text", "floating", []),
            _Text("text", "kept", [_Prov(1, _box(58, 680))]),
        ])
        self.assertEqual([b.text for b in docling_parser.pages_of(doc)[0]],
                         ["kept"])


class ParserChoiceTest(unittest.TestCase):
    def setUp(self):
        # Docling is an experimental option (P02.M01.S02.T03): the
        # baseline profile would ignore it.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = settings.override(Settings(data_dir=Path(tmp.name),
                                         ingest_profile="experimental"))
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_pymupdf_is_the_default_and_unchanged(self):
        result = ingest_document(pdf_bytes([BODY]), domain=None, doc_id="book")
        self.assertEqual(result.parser_version, PARSER_VERSION)
        self.assertNotIn("PARSER_FALLBACK", result.warnings)
        self.assertTrue(all(c["parser_version"] == PARSER_VERSION
                            for c in result.chunks))

    def test_a_docling_failure_falls_back_and_says_so(self):
        data = pdf_bytes([BODY])
        default = ingest_document(data, domain=None, doc_id="book")
        with mock.patch.object(docling_parser, "convert",
                               side_effect=ImportError("no docling")):
            result = ingest_document(data, domain=None, doc_id="book",
                                     parser="docling")
        self.assertIn("PARSER_FALLBACK", result.warnings)
        self.assertEqual(result.parser_version, PARSER_VERSION)
        self.assertEqual([c["text"] for c in result.chunks],
                         [c["text"] for c in default.chunks])

    def test_docling_blocks_are_chunked_with_its_version(self):
        doc = _Doc([_Text("text", BODY, [_Prov(1, _box(58, 700))])])
        with mock.patch.object(docling_parser, "convert", return_value=doc), \
                mock.patch.object(docling_parser, "version",
                                  return_value="docling-9.9"):
            result = ingest_document(pdf_bytes([BODY]), domain=None,
                                     doc_id="book", parser="docling")
        self.assertEqual(result.parser_version, "docling-9.9")
        self.assertNotIn("PARSER_FALLBACK", result.warnings)
        self.assertTrue(result.chunks)
        self.assertTrue(all(c["parser_version"] == "docling-9.9"
                            for c in result.chunks))
        self.assertTrue(all(c["page_index"] == 0 for c in result.chunks))

    def test_an_unknown_parser_is_refused(self):
        with self.assertRaisesRegex(ValueError, "parser"):
            ingest_document(pdf_bytes([BODY]), domain=None, doc_id="book",
                            parser="tesseract")


if __name__ == "__main__":
    unittest.main()
