"""Bounded, offline document parsers with one locator/offset contract.

Offsets address ParsedDocument.text, never raw DOCX/HTML bytes. Text/Markdown
keep their decoded UTF-8 text exactly; XML/HTML/PDF expose normalized text and
structural locators. No parser follows links, executes markup or extracts ZIPs.
"""

from __future__ import annotations

import io
import re
import zipfile
import zlib
from html.parser import HTMLParser
from typing import Any, Literal
from xml.etree import ElementTree

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import cancel

DocumentFormat = Literal["pdf", "docx", "html", "txt", "md"]
FORMATS = ("pdf", "docx", "html", "txt", "md")
_VERSIONS = {"docx": "docx-xml-2", "html": "html-text-1",
             "txt": "utf8-text-1", "md": "markdown-lines-1"}
TEXT_CHUNKER_VERSION = "parsed-chars-800-120-v1"


class DocumentParseError(ValueError):
    """Unsupported, damaged, unsafe, empty or incorrectly encoded input."""


class ParseLimitError(DocumentParseError):
    """A parser resource limit was exceeded before indexing."""


class EmptyParseError(DocumentParseError):
    """The parser found no text to index."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ParserLimits(_Model):
    max_input_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    max_expanded_bytes: int = Field(default=100 * 1024 * 1024, ge=1)
    max_members: int = Field(default=2000, ge=1)
    max_text_chars: int = Field(default=10_000_000, ge=1)
    max_blocks: int = Field(default=100_000, ge=1)
    max_markup_depth: int = Field(default=128, ge=1)
    max_markup_events: int = Field(default=1_000_000, ge=1)
    max_xml_nodes: int = Field(default=500_000, ge=1)


class ParsedBlock(_Model):
    text: str = Field(min_length=1)
    kind: Literal["paragraph", "heading", "table", "list", "code"] = "paragraph"
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    locator: str = Field(min_length=1)
    section_path: tuple[str, ...] = ()
    page_index: int | None = Field(default=None, ge=0)
    page_label: str | None = None
    bbox: tuple[tuple[float, float, float, float], ...] = ()
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    cells: tuple[str, ...] = ()
    table_id: int | None = None


class ParsedDocument(_Model):
    format: DocumentFormat
    text: str
    blocks: tuple[ParsedBlock, ...] = Field(min_length=1)
    parser_version: str
    pages: int | None = Field(default=None, ge=0)
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_offsets(self) -> ParsedDocument:
        previous = 0
        if self.format != "pdf" and self.pages is not None:
            raise ValueError("a pageless document cannot have a page count")
        for block in self.blocks:
            if block.char_start < previous or block.char_end > len(self.text) \
                    or self.text[block.char_start:block.char_end] != block.text:
                raise ValueError("block offsets do not identify its parsed text")
            if block.page_index is None and block.page_label is not None:
                raise ValueError("a pageless block cannot have a page label")
            if self.format != "pdf" and (block.page_index is not None
                    or block.line_start is None or block.line_end is None):
                raise ValueError("pageless formats require line locators, not pages")
            if block.line_start is not None and (
                    block.line_end is None or block.line_end < block.line_start):
                raise ValueError("invalid line locator")
            previous = block.char_end
        return self


def parser_version(format: str) -> str:
    if format == "pdf":
        from .ingest import PARSER_VERSION

        return PARSER_VERSION
    try:
        return _VERSIONS[format]
    except KeyError:
        raise DocumentParseError(f"unsupported format {format!r}") from None


def _decode(data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig", errors="strict")
    except UnicodeError:
        raise DocumentParseError("invalid encoding: UTF-8 is required") from None
    if any(ord(ch) < 32 and ch not in "\t\r\n\f" for ch in text):
        raise DocumentParseError("binary/control characters in text input")
    return text


class _Builder:
    def __init__(self, limits: ParserLimits) -> None:
        self.limits = limits
        self.parts: list[str] = []
        self.blocks: list[ParsedBlock] = []
        self.warnings: list[str] = []
        self.length = 0
        self.line = 1

    def add(self, text: str, **fields: Any) -> None:
        cancel.check("parse")
        text = re.sub(r"\r\n?|\x85|\u2028|\u2029", "\n", text)
        if not text.strip():
            return
        if len(self.blocks) >= self.limits.max_blocks:
            raise ParseLimitError("document exceeds max_blocks")
        start = self.length + (2 if self.parts else 0)
        end = start + len(text)
        if end > self.limits.max_text_chars:
            raise ParseLimitError("document exceeds max_text_chars")
        line = self.line + (2 if self.parts else 0)
        if fields.get("page_index") is None:
            fields.update(line_start=line, line_end=line + text.count("\n"))
        self.blocks.append(ParsedBlock(text=text, char_start=start, char_end=end, **fields))
        self.parts.append(text)
        self.length, self.line = end, line + text.count("\n")

    def finish(self, format: DocumentFormat, pages: int | None = None) -> ParsedDocument:
        if not self.blocks:
            raise EmptyParseError("document contains no usable text")
        return ParsedDocument(format=format, text="\n\n".join(self.parts),
                              blocks=tuple(self.blocks), pages=pages,
                              parser_version=parser_version(format),
                              warnings=tuple(dict.fromkeys(self.warnings)))


def _lines(data: bytes, format: DocumentFormat, limits: ParserLimits) -> ParsedDocument:
    text = _decode(data)
    if len(text) > limits.max_text_chars:
        raise ParseLimitError("document exceeds max_text_chars")
    blocks: list[ParsedBlock] = []
    headings: dict[int, str] = {}
    offset, table = 0, 0
    fence: str | None = None
    in_table = False
    for number, raw in enumerate(text.splitlines(keepends=True), 1):
        cancel.check("parse")
        value = raw.rstrip("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
        if value.strip():
            kind: Literal["paragraph", "heading", "table", "list", "code"] = "paragraph"
            cells: tuple[str, ...] = ()
            if format == "md":
                marker = re.match(r"^ {0,3}(`{3,}|~{3,})", value)
                if fence is not None:
                    kind = "code"
                    if marker and marker.group(1)[0] == fence[0] \
                            and len(marker.group(1)) >= len(fence):
                        fence = None
                elif marker:
                    fence, kind = marker.group(1), "code"
                elif heading := re.match(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", value):
                    level, title = len(heading.group(1)), heading.group(2)
                    headings = {n: h for n, h in headings.items() if n < level}
                    headings[level] = title
                    kind = "heading"
                elif value.strip().startswith("|") and value.strip().endswith("|"):
                    kind = "table"
                    cells = tuple(cell.strip() for cell in value.strip()[1:-1].split("|"))
                elif re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", value):
                    kind = "list"
            if kind == "table" and not in_table:
                table += 1
            in_table = kind == "table"
            if len(blocks) >= limits.max_blocks:
                raise ParseLimitError("document exceeds max_blocks")
            blocks.append(ParsedBlock(text=value, kind=kind, char_start=offset,
                char_end=offset + len(value), locator=f"lines:{number}-{number}",
                line_start=number, line_end=number,
                section_path=tuple(headings[n] for n in sorted(headings)), cells=cells,
                table_id=table if kind == "table" else None))
        offset += len(raw)
    if not blocks:
        raise EmptyParseError("document contains no usable text")
    return ParsedDocument(format=format, text=text, blocks=tuple(blocks),
                          parser_version=parser_version(format))


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _xml(data: bytes, limits: ParserLimits) -> ElementTree.Element:
    text = _decode(data)
    if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
        raise DocumentParseError("XML DTD/entity declarations are not supported")
    try:
        # DTD/entities and unsupported encodings were rejected above; no resource resolver.
        parser: ElementTree.XMLPullParser[ElementTree.Element] = ElementTree.XMLPullParser(
            events=("start", "end"))
        root: ElementTree.Element | None = None
        count, depth = 0, 0
        for offset in range(0, len(text), 65536):
            cancel.check("parse")
            parser.feed(text[offset:offset + 65536])
            for item in parser.read_events():
                if len(item) != 2:
                    raise DocumentParseError("unexpected XML event")
                event, node = item
                if not isinstance(node, ElementTree.Element):
                    raise DocumentParseError("unexpected XML node")
                if event == "start":
                    if root is None:
                        root = node
                    count, depth = count + 1, depth + 1
                    if count > limits.max_xml_nodes or depth > limits.max_markup_depth:
                        raise ParseLimitError("DOCX exceeds XML structure limits")
                else:
                    depth -= 1
        parser.close()
        if root is None:
            raise DocumentParseError("empty DOCX XML")
        return root
    except ElementTree.ParseError:
        raise DocumentParseError("invalid DOCX XML") from None


def _paragraph(node: ElementTree.Element) -> str:
    parts = []
    for child in node.iter():
        if child.tag == _W + "t":
            parts.append(child.text or "")
        elif child.tag == _W + "tab":
            parts.append("\t")
        elif child.tag in (_W + "br", _W + "cr"):
            parts.append("\n")
    return "".join(parts)


def _is_list_paragraph(node: ElementTree.Element) -> bool:
    """Recognize declared list structure; never guess actual Word labels."""
    numbering = node.find(f"{_W}pPr/{_W}numPr")
    if numbering is not None:
        num_id = numbering.find(_W + "numId")
        # OOXML numId=0 explicitly removes numbering, even on a list style.
        return num_id is None or num_id.get(_W + "val") != "0"
    style = node.find(f"{_W}pPr/{_W}pStyle")
    return bool(style is not None and re.fullmatch(
        r"List(?:Paragraph|Bullet[1-9]?|Number[1-9]?)",
        style.get(_W + "val", ""), re.IGNORECASE))


def _cell_text(cell: ElementTree.Element, builder: _Builder) -> str:
    """Preserve cell order, including nested table text; report flattening."""
    parts = []
    for child in cell:
        cancel.check("parse")
        if child.tag == _W + "p":
            parts.append(_paragraph(child))
        elif child.tag == _W + "tbl":
            builder.warnings.append("DOCX_NESTED_TABLE_FLATTENED")
            parts.extend("\t".join(_cell_text(nested, builder)
                for nested in row.findall(_W + "tc")) for row in child.findall(_W + "tr"))
        elif child.tag != _W + "tcPr":
            builder.warnings.append("DOCX_UNSUPPORTED_STRUCTURE")
    return "\n".join(parts)


def _docx(data: bytes, limits: ParserLimits) -> ParsedDocument:
    builder = _Builder(limits)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if any(e.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                   for e in entries):
                raise DocumentParseError("DOCX supports only stored/deflated ZIP members")
            if len(entries) > limits.max_members or sum(e.file_size for e in entries) \
                    > limits.max_expanded_bytes:
                raise ParseLimitError("DOCX exceeds archive expansion limits")
            if len({e.filename for e in entries}) != len(entries):
                raise DocumentParseError("DOCX has duplicate archive members")
            def bounded_read(name: str) -> bytes:
                with archive.open(name) as member:
                    value = member.read(limits.max_expanded_bytes + 1)
                if len(value) > limits.max_expanded_bytes:
                    raise ParseLimitError("DOCX member exceeds expansion limit")
                return value

            types = _xml(bounded_read("[Content_Types].xml"), limits)
            main_type = ("application/vnd.openxmlformats-officedocument."
                         "wordprocessingml.document.main+xml")
            if not any(n.get("PartName") == "/word/document.xml" and
                       n.get("ContentType") == main_type for n in types):
                raise DocumentParseError("archive is not a DOCX document")
            # These parts may supply numbering inherited through custom
            # paragraph/heading styles. We do not resolve their labels or
            # inheritance; make that loss explicit even without direct numPr.
            for part, suffix, warning in (
                    ("word/numbering.xml", "numbering+xml",
                     "DOCX_NUMBERING_DEFINITIONS_UNRESOLVED"),
                    ("word/styles.xml", "styles+xml",
                     "DOCX_STYLE_INHERITANCE_UNRESOLVED")):
                if part in archive.namelist() or any(
                        n.get("ContentType", "").endswith(suffix) for n in types):
                    builder.warnings.append(warning)
            del types
            root = _xml(bounded_read("word/document.xml"), limits)
            if any(e.filename.startswith(("word/media/", "word/embeddings/")) for e in entries):
                builder.warnings.append("DOCX_EMBEDDED_CONTENT_IGNORED")
    except (zipfile.BadZipFile, KeyError, RuntimeError, NotImplementedError,
            zlib.error, EOFError, UnicodeError, OSError):
        raise DocumentParseError("invalid or encrypted DOCX archive") from None
    body = root.find(_W + "body")
    if root.tag != _W + "document" or body is None:
        raise DocumentParseError("DOCX has no document body")
    # Numbering/style inheritance and generated labels are not resolved.
    # Include lists in cells: their text survives, but labels still may not.
    if any(_is_list_paragraph(p) for p in body.iter(_W + "p")):
        builder.warnings.append("DOCX_LIST_LABELS_UNRESOLVED")
    headings: dict[int, str] = {}
    table = 0
    for number, node in enumerate(body):
        cancel.check("parse")
        if node.tag == _W + "p":
            text = _paragraph(node)
            style = node.find(f"{_W}pPr/{_W}pStyle")
            name = style.get(_W + "val", "") if style is not None else ""
            match = re.fullmatch(r"Heading([1-6])", name, re.IGNORECASE)
            if match:
                level = int(match.group(1))
                headings = {n: h for n, h in headings.items() if n < level}
                headings[level] = text
            kind = "heading" if match else "list" if _is_list_paragraph(node) else "paragraph"
            builder.add(text, kind=kind,
                        section_path=tuple(headings[n] for n in sorted(headings)),
                        locator=f"docx:body:{number}")
        elif node.tag == _W + "tbl":
            table += 1
            for row_number, row in enumerate(node.findall(_W + "tr")):
                cells = tuple(_cell_text(cell, builder) for cell in row.findall(_W + "tc"))
                builder.add("\t".join(cells), kind="table", cells=cells, table_id=table,
                    section_path=tuple(headings[n] for n in sorted(headings)),
                    locator=f"docx:body:{number}:row:{row_number}")
        elif node.tag != _W + "sectPr":
            builder.warnings.append("DOCX_UNSUPPORTED_STRUCTURE")
    if root.find(".//" + _W + "ins") is not None or root.find(".//" + _W + "del") is not None:
        builder.warnings.append("DOCX_TRACKED_CHANGES")
    if root.find(".//" + _W + "gridSpan") is not None \
            or root.find(".//" + _W + "vMerge") is not None:
        builder.warnings.append("DOCX_MERGED_CELLS")
    return builder.finish("docx")


_DROP = {"head", "script", "style", "iframe", "object", "svg", "math", "form",
         "textarea", "button", "select", "template", "noscript", "audio", "video",
         "canvas", "applet"}
_VOID = {"link", "meta", "base", "input", "embed", "img", "source", "track", "area"}
_BLOCKS = {"p", "div", "section", "article", "header", "footer", "aside", "main",
           "blockquote", "pre", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6"}


class _HTML(HTMLParser):
    def __init__(self, builder: _Builder) -> None:
        super().__init__(convert_charrefs=True)
        self.builder = builder
        self.parts: list[str] = []
        self.suppressed: list[str] = []
        self.headings: dict[int, str] = {}
        self.tag = "p"
        self.in_cell = False
        self.cells: list[str] = []
        self.table = 0
        self.table_open = False
        self.nested_tables = 0
        self.markup_events = 0

    def _tick(self) -> None:
        cancel.check("parse")
        self.markup_events += 1
        if self.markup_events > self.builder.limits.max_markup_events:
            raise ParseLimitError("HTML exceeds markup event limit")

    def _row(self) -> None:
        self.builder.add("\t".join(self.cells), kind="table", cells=tuple(self.cells),
            table_id=self.table,
            section_path=tuple(self.headings[n] for n in sorted(self.headings)),
            locator=f"html:table:{self.table}:row:{len(self.builder.blocks)}")
        self.cells = []

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self.parts)).strip()
        self.parts = []
        if not text:
            return
        kind = "paragraph"
        if re.fullmatch(r"h[1-6]", self.tag):
            level = int(self.tag[1])
            self.headings = {n: h for n, h in self.headings.items() if n < level}
            self.headings[level] = text
            kind = "heading"
        elif self.tag == "li":
            kind = "list"
        elif self.tag == "pre":
            kind = "code"
        self.builder.add(text, kind=kind,
            section_path=tuple(self.headings[n] for n in sorted(self.headings)),
            locator=f"html:block:{len(self.builder.blocks)}")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._tick()
        if self.suppressed:
            if tag not in _VOID and tag not in {"br", "hr", "wbr"}:
                if len(self.suppressed) >= self.builder.limits.max_markup_depth:
                    raise ParseLimitError("HTML exceeds markup depth limit")
                self.suppressed.append(tag)
            return
        if tag in _DROP:
            if not self.in_cell:
                self._flush()
            self.suppressed.append(tag)
            self.builder.warnings.append("HTML_ACTIVE_CONTENT_REMOVED")
        elif tag in _VOID:
            self.builder.warnings.append("HTML_ACTIVE_CONTENT_REMOVED")
        elif tag == "table" and self.table_open:
            self.nested_tables += 1
            if self.nested_tables > self.builder.limits.max_markup_depth:
                raise ParseLimitError("HTML exceeds nested table depth limit")
            self.parts.append(" ")
            self.builder.warnings.append("HTML_NESTED_TABLE_FLATTENED")
        elif self.nested_tables:
            if tag in {"td", "th", "tr", "p", "div"}:
                self.parts.append(" ")
        elif tag == "table":
            self._flush()
            self.table += 1
            self.table_open = True
        elif tag in {"td", "th"}:
            if self.in_cell:
                self.handle_endtag("td")
                self.builder.warnings.append("HTML_INCOMPLETE_TABLE")
            self.in_cell = True
            self.parts = []
        elif tag in _BLOCKS and not self.in_cell:
            self._flush()
            self.tag = tag
        elif tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        self._tick()
        if self.suppressed:
            if tag == self.suppressed[-1]:
                self.suppressed.pop()
            elif tag in self.suppressed:
                # Malformed matching is bounded by max_markup_depth above.
                self.suppressed = self.suppressed[:self.suppressed.index(tag)]
            return
        if self.nested_tables:
            if tag == "table":
                self.nested_tables -= 1
            self.parts.append(" ")
            return
        if tag in {"td", "th"}:
            self.cells.append(re.sub(r"\s+", " ", "".join(self.parts)).strip())
            self.parts, self.in_cell = [], False
        elif tag == "tr":
            if self.in_cell:
                self.handle_endtag("td")
                self.builder.warnings.append("HTML_INCOMPLETE_TABLE")
            self._row()
        elif tag == "table":
            if self.in_cell:
                self.handle_endtag("td")
            if self.cells:
                self.builder.warnings.append("HTML_INCOMPLETE_TABLE")
                self._row()
            self.table_open = False
        elif tag in _BLOCKS:
            if self.in_cell:
                self.parts.append("\n")
            else:
                self._flush()
                self.tag = "p"

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        cancel.check("parse")
        if not self.suppressed:
            self.parts.append(data)

    def handle_comment(self, data: str) -> None:
        self._tick()

    def handle_decl(self, decl: str) -> None:
        self._tick()


def _html(data: bytes, limits: ParserLimits) -> ParsedDocument:
    builder = _Builder(limits)
    parser = _HTML(builder)
    parser.feed(_decode(data))
    parser.close()
    if parser.in_cell:
        parser.handle_endtag("td")
        builder.warnings.append("HTML_INCOMPLETE_TABLE")
    if parser.cells:
        builder.warnings.append("HTML_INCOMPLETE_TABLE")
        parser._row()
    parser._flush()
    return builder.finish("html")


def _pdf(data: bytes, limits: ParserLimits, domain: str | None,
         allow_scanned: bool) -> ParsedDocument:
    import pymupdf

    from . import ingest
    from .domain import resolve_adapter

    if ingest._PDF_MAGIC not in data[:ingest._PDF_MAGIC_WINDOW]:
        raise DocumentParseError("not a PDF")
    try:
        pdf_api: Any = pymupdf  # PyMuPDF's runtime bindings are not typed.
        doc = pdf_api.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentParseError(f"unreadable PDF ({type(exc).__name__})") from None
    builder = _Builder(limits)
    try:
        if doc.needs_pass:
            raise DocumentParseError("password-protected PDF")
        try:
            share = ingest._check_text_layer(doc, allow_scanned)
        except ingest.ScannedPdfError as exc:
            raise DocumentParseError(str(exc)) from None
        if share:
            builder.warnings.append("PARTLY_SCANNED")
        adapter = resolve_adapter(domain)
        drop, hyphens = ingest._book_layout(doc)
        units = ingest.UnitState()
        for number in range(len(doc)):
            cancel.check("parse")
            page = doc.load_page(number)
            blocks, printed = ingest.page_blocks(page, drop, hyphens, adapter.text_profile)
            labels, units = ingest.block_units([b.text for b in blocks], adapter.unit_patterns,
                adapter.unit_lines, adapter.text_profile, units)
            for block, (section, _) in zip(blocks, labels, strict=True):
                builder.add(block.text, page_index=number,
                    page_label=ingest.page_label(page, printed), bbox=(block.bbox,),
                    section_path=tuple(section), locator=f"pdf:page:{number}")
        return builder.finish("pdf", pages=len(doc))
    finally:
        doc.close()


def parse_document(data: bytes, *, format: DocumentFormat,
                   limits: ParserLimits | None = None, domain: str | None = None,
                   allow_scanned: bool = False) -> ParsedDocument:
    """Parse explicit-format bytes without IO, model calls or indexing.

    HTML yields inert text only. DOCX keeps headings/table rows and rejects
    DTD/entities and archive expansion beyond the limits. TXT/MD are strict
    UTF-8; invalid input cannot become an empty successful document.
    """
    limits = limits or ParserLimits()
    cancel.check("parse")
    if format not in FORMATS:
        raise DocumentParseError(f"unsupported format {format!r}")
    if len(data) > limits.max_input_bytes:
        raise ParseLimitError("document exceeds max_input_bytes")
    if format == "pdf":
        return _pdf(data, limits, domain, allow_scanned)
    if format == "docx":
        return _docx(data, limits)
    if format == "html":
        return _html(data, limits)
    return _lines(data, format, limits)
