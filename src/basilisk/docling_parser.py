"""Docling behind the parser port (Master TZ v2 P02.M01.S02.T01).

Why: PyMuPDF's text blocks lose table structure on SRD 5.1 (ruleless
tables, ARCHITECTURE.md §4 "PyMuPDF find_tables()": revisit only with a
layout model). Docling is such a model: it orders two-column pages and
recognises tables. It is heavy, so it is an optional extra
(`basilisk[docling]`) chosen per ingest, never automatic: PyMuPDF stays
the default until a measured A/B says otherwise
(docs/reports/parser-docling-vs-pymupdf.md).

Docling only replaces "page -> text blocks". The PyMuPDF document still
does the text-layer check, the matter scan and the page labels, and the
blocks go through the same cleaning and chunking, so a chunk differs only
in what text it holds and in its `parser_version`.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from io import BytesIO
from typing import Any

from .domain import TextProfile
from .ingest import PageBlock, clean_block


def version() -> str:
    """parser_version of chunks this parser made."""
    return f"docling-{importlib.metadata.version('docling')}"


def convert(data: bytes) -> Any:
    """Docling's document for PDF bytes: layout and table-structure
    models, no OCR (scans are refused upstream; KNOWN_ISSUES.md #4).
    Raises ImportError without the `docling` extra, and Docling's own
    errors on a conversion it cannot finish."""
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    converter = DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    stream = DocumentStream(name="document.pdf", stream=BytesIO(data))
    return converter.convert(stream, raises_on_error=True).document


KeepHyphen = Callable[[str, str], bool] | None


def _table_text(item: Any, keep_hyphen: KeepHyphen,
                profile: TextProfile | None) -> str:
    """One line per row, its cells left to right: a row stays contiguous
    in one chunk ("Plate 1,500 gp 18 ..."), as retrieval needs. A cell
    spanning columns repeats in the grid; it is kept once. Pure."""
    lines = []
    for row in item.data.grid:
        cells: list[str] = []
        for cell in row:
            text = clean_block(cell.text or "", keep_hyphen, profile)
            if text and (not cells or cells[-1] != text):
                cells.append(text)
        if cells:
            lines.append(" ".join(cells))
    return "\n".join(lines)


def pages_of(doc: Any, keep_hyphen: KeepHyphen = None,
             profile: TextProfile | None = None) -> dict[int, list[PageBlock]]:
    """{0-based page index: cleaned blocks in Docling's reading order}.

    Body items only: Docling keeps running headers, footers and page
    numbers apart (furniture), so nothing here needs the PyMuPDF
    header-repeat heuristics. Bboxes go from Docling's bottom-left origin
    to ours (PDF points, top-left origin, y down). Pure over the document.
    """
    pages: dict[int, list[PageBlock]] = {}
    for item, _level in doc.iterate_items():
        if not getattr(item, "prov", None):
            continue
        if hasattr(item, "data"):  # a table
            text = _table_text(item, keep_hyphen, profile)
        else:
            text = clean_block(getattr(item, "text", "") or "", keep_hyphen,
                               profile)
        if not text:
            continue
        prov = item.prov[0]
        box = prov.bbox.to_top_left_origin(doc.pages[prov.page_no].size.height)
        pages.setdefault(prov.page_no - 1, []).append(
            PageBlock(text, (box.l, box.t, box.r, box.b)))
    return pages
