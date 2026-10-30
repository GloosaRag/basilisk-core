"""One parser contract for real PDF/DOCX/HTML/TXT/MD bytes (P02.M02.S01.T01)."""

from __future__ import annotations

import io
import struct
import unittest
import zipfile
from unittest import mock

from basilisk import citations, ingest, llm
from basilisk.api import (
    AskRequest,
    Credentials,
    IngestRequest,
    ParsedDocument,
    RagEngine,
    parse_document,
)
from basilisk.parsers import DocumentParseError, ParseLimitError, ParserLimits
from tests import test_documents_api as documents_api
from tests.test_ingest_document import RULE, pdf_bytes

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def docx_bytes(xml=None):
    xml = xml or f'''<w:document xmlns:w="{W}"><w:body>
      <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Rules</w:t></w:r></w:p>
      <w:p><w:r><w:t>Привіт — Hello — Привет</w:t></w:r></w:p>
      <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Plate</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>1500 gp</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
    </w:body></w:document>'''
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.'
            'openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'))
        archive.writestr("_rels/.rels", (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="r1" Type="http://schemas.openxmlformats.org/'
            'officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/></Relationships>'))
        archive.writestr("word/document.xml", xml)
    return out.getvalue()


SOURCES = {
    "pdf": lambda: pdf_bytes([RULE * 4]),
    "docx": docx_bytes,
    "html": lambda: (b"<h1>Rules</h1><p>A grapple rule.</p><table><tr>"
                     b"<td>Plate</td><td>1500 gp</td></tr></table>"),
    "txt": lambda: "Привіт — Hello — Привет\r\nA grapple rule.\r\n".encode(),
    "md": lambda: ("# Rules\nПривіт — Hello — Привет\n\n| Item | Cost |\n"
                   "|---|---|\n| Plate | 1500 gp |\n").encode(),
}


class SharedParserContractTest(unittest.TestCase):
    def test_every_format_has_structure_exact_offsets_and_honest_locators(self):
        for fmt, source in SOURCES.items():
            with self.subTest(format=fmt):
                doc = parse_document(source(), format=fmt)
                self.assertIsInstance(doc, ParsedDocument)
                self.assertEqual(doc.format, fmt)
                self.assertTrue(doc.parser_version)
                self.assertTrue(doc.blocks)
                previous = 0
                for block in doc.blocks:
                    self.assertGreaterEqual(block.char_start, previous)
                    self.assertEqual(doc.text[block.char_start:block.char_end], block.text)
                    previous = block.char_end
                    if fmt == "pdf":
                        self.assertIsNotNone(block.page_index)
                        self.assertIsNotNone(block.page_label)
                        self.assertTrue(block.bbox)
                    else:
                        self.assertIsNone(doc.pages)
                        self.assertIsNone(block.page_index)
                        self.assertIsNone(block.page_label)
                        self.assertIsNotNone(block.line_start)
                        self.assertTrue(block.locator)

    def test_docx_preserves_heading_hierarchy_and_table_cells(self):
        doc = parse_document(docx_bytes(), format="docx")
        self.assertEqual(doc.blocks[0].kind, "heading")
        body = next(b for b in doc.blocks if "Привіт" in b.text)
        self.assertEqual(body.section_path, ("Rules",))
        row = next(b for b in doc.blocks if b.kind == "table")
        self.assertEqual(row.cells, ("Plate", "1500 gp"))

    def test_html_drops_active_content_without_following_urls(self):
        source = b'''<html><head><script>secret()</script></head><body>
          <h1>Rules</h1><p onclick="steal()">Use <b>grapple</b>.</p>
          <script src="http://127.0.0.1/secret">evil()</script>
          <iframe src="file:///etc/passwd">hidden</iframe>
          <svg><script>svg-evil</script></svg><p>Visible</p></body></html>'''
        with mock.patch("socket.create_connection", side_effect=AssertionError("network")):
            doc = parse_document(source, format="html")
        self.assertIn("Use grapple.", doc.text)
        for forbidden in ("secret", "steal", "evil", "hidden", "file://", "127.0.0.1"):
            self.assertNotIn(forbidden, doc.text)
        self.assertIn("HTML_ACTIVE_CONTENT_REMOVED", doc.warnings)

    def test_txt_and_markdown_keep_decoded_text_and_crlf_offsets(self):
        for fmt in ("txt", "md"):
            data = SOURCES[fmt]()
            doc = parse_document(data, format=fmt)
            self.assertEqual(doc.text, data.decode("utf-8"))
            self.assertIn("Привіт", doc.text)

    def test_markdown_fenced_code_does_not_create_fake_sections(self):
        doc = parse_document(b"# Rules\n```js\n# Not a heading\nalert('data')\n```\nText\n",
                             format="md")
        fake = next(b for b in doc.blocks if b.text == "# Not a heading")
        self.assertEqual(fake.kind, "code")
        self.assertEqual(fake.section_path, ("Rules",))

    def test_invalid_encoding_or_binary_text_fails_instead_of_empty_success(self):
        for fmt in ("txt", "md", "html"):
            for data in (b"\xff\xfe\x00bad", b"hello\x00binary"):
                with self.subTest(format=fmt, data=data), self.assertRaises(DocumentParseError):
                    parse_document(data, format=fmt)

    def test_docx_entities_and_zip_bombs_are_rejected(self):
        entity = (f'<!DOCTYPE x [<!ENTITY x "boom">]><w:document xmlns:w="{W}">'
                  '<w:body><w:p>&x;</w:p></w:body></w:document>')
        with self.assertRaises(DocumentParseError):
            parse_document(docx_bytes(entity), format="docx")
        with self.assertRaises(ParseLimitError):
            parse_document(docx_bytes(), format="docx", limits=ParserLimits(max_expanded_bytes=100))

    def test_corrupt_docx_deflate_is_a_parser_error(self):
        data = bytearray(docx_bytes())
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            offset = archive.getinfo("word/document.xml").header_offset
        name_size, extra_size = struct.unpack_from("<HH", data, offset + 26)
        start = offset + 30 + name_size + extra_size
        data[start] = 0x07  # reserved deflate block type
        with self.assertRaises(DocumentParseError):
            parse_document(bytes(data), format="docx")

    def test_nonstandard_docx_compression_is_rejected_before_decompression(self):
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(docx_bytes())) as source, \
                zipfile.ZipFile(out, "w", zipfile.ZIP_BZIP2) as target:
            for entry in source.infolist():
                target.writestr(entry.filename, source.read(entry.filename))
        with self.assertRaisesRegex(DocumentParseError, "stored/deflated"):
            parse_document(out.getvalue(), format="docx")

    def test_nested_docx_tables_keep_text_order_with_an_explicit_warning(self):
        xml = f'''<w:document xmlns:w="{W}"><w:body><w:tbl><w:tr><w:tc>
          <w:p><w:r><w:t>Before</w:t></w:r></w:p><w:tbl><w:tr><w:tc>
          <w:p><w:r><w:t>CRUCIAL NESTED RULE</w:t></w:r></w:p>
          </w:tc></w:tr></w:tbl><w:p><w:r><w:t>After</w:t></w:r></w:p>
          </w:tc></w:tr></w:tbl></w:body></w:document>'''
        doc = parse_document(docx_bytes(xml), format="docx")
        self.assertLess(doc.text.index("Before"), doc.text.index("CRUCIAL NESTED RULE"))
        self.assertLess(doc.text.index("CRUCIAL NESTED RULE"), doc.text.index("After"))
        self.assertIn("DOCX_NESTED_TABLE_FLATTENED", doc.warnings)

    def test_html_and_xml_depth_and_event_limits_fail_early(self):
        html = b"<form>" + b"<span>" * 20 + b"hidden" + b"</span>" * 20 + b"</form>"
        with self.assertRaises(ParseLimitError):
            parse_document(html, format="html", limits=ParserLimits(max_markup_depth=8))
        with self.assertRaises(ParseLimitError):
            parse_document(b"<br>" * 20 + b"text", format="html",
                            limits=ParserLimits(max_markup_events=8))
        with self.assertRaises(ParseLimitError):
            parse_document(docx_bytes(), format="docx", limits=ParserLimits(max_xml_nodes=4))

    def test_cancellation_is_checked_while_processing_markup(self):
        from basilisk import cancel

        calls = 0

        def check(stage):
            nonlocal calls
            calls += 1
            if calls > 5:
                raise cancel.OperationCancelled("cancelled", stage)

        with mock.patch.object(cancel, "check", side_effect=check), \
                self.assertRaises(cancel.OperationCancelled):
            parse_document(b"<form>" + b"<x>" * 30, format="html")

    def test_incomplete_and_nested_html_tables_report_structure_loss(self):
        doc = parse_document(b"<table><tr><td>Before<table><tr><td>Nested</td>"
            b"</tr></table>After</td></tr></table>", format="html")
        self.assertIn("Nested", doc.text)
        self.assertIn("HTML_NESTED_TABLE_FLATTENED", doc.warnings)
        incomplete = parse_document(b"<table><tr><td>Rule", format="html")
        self.assertIn("Rule", incomplete.text)
        self.assertIn("HTML_INCOMPLETE_TABLE", incomplete.warnings)

    def test_input_and_output_limits_are_enforced(self):
        with self.assertRaises(ParseLimitError):
            parse_document(b"abcd", format="txt", limits=ParserLimits(max_input_bytes=3))
        with self.assertRaises(ParseLimitError):
            parse_document(b"a\nb\nc", format="txt", limits=ParserLimits(max_blocks=2))
        with self.assertRaises(ParseLimitError):
            parse_document(b"abcd", format="txt", limits=ParserLimits(max_text_chars=3))

    def test_format_mismatch_and_empty_documents_are_clear_errors(self):
        for data, fmt in ((b"PKgarbage", "docx"), (b"not a PDF", "pdf"),
                          (b" \n\t", "txt"), (b"<script>only evil</script>", "html")):
            with self.subTest(format=fmt), self.assertRaises(DocumentParseError):
                parse_document(data, format=fmt)


class PagelessIngestionTest(unittest.TestCase):
    setUp = documents_api.DocumentsApiTest.setUp

    def test_every_non_pdf_format_indexes_without_fake_pages(self):
        engine = RagEngine()
        for fmt in ("txt", "md", "docx", "html"):
            with self.subTest(format=fmt):
                notebook = "nb-" + fmt
                context = documents_api.in_notebook(notebook)
                data = SOURCES[fmt]()
                doc = engine.ingest(IngestRequest(notebook=notebook, format=fmt),
                                     data, context=context)
                self.assertIsNone(doc.pages)
                self.assertEqual(doc.format, fmt)
                (again,) = engine.list_documents(context=context)
                self.assertEqual(again.format, fmt)
                # An unchanged re-upload must not re-parse the new format.
                with mock.patch.object(ingest, "ingest_document", side_effect=AssertionError):
                    duplicate = engine.ingest(IngestRequest(notebook=notebook, format=fmt),
                                               data, context=context)
                self.assertFalse(duplicate.created)

    def test_line_citations_round_trip_in_ordinary_and_streamed_answers(self):
        from basilisk import retrieve
        from basilisk.api import Ports
        from tests.test_api import Recorder

        engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: "en"))
        context = documents_api.in_notebook("nb")
        doc = engine.ingest(IngestRequest(notebook="nb", format="md"),
                             b"# Rules\nA grapple rule.\n", context=context)
        row = next(r for r in retrieve.open_index().rows if r.text == "A grapple rule.")
        hit = {"id": row.id, "text": row.text, "metadata": row.metadata, "score": 1.0}
        marker = f"[{doc.doc_id}, lines.2-2]"
        provider = Recorder()
        provider.complete = lambda system, user: "A grapple rule. " + marker
        engine = RagEngine(ports=Ports(fanout_fn=lambda *a, **kw: [hit],
                                       query_lang_detect_fn=lambda q: "en"))
        req = AskRequest(query="grapple", notebook="nb", use_intent=False)
        streamed = list(engine.ask_stream(req, Credentials(), provider, context=context))[-1]
        for result in (engine.ask(req, Credentials(), provider, context=context), streamed.result):
            self.assertEqual(result.invalid_citations, [])
            (citation,) = result.citations
            self.assertIsNone(citation.page_label)
            self.assertIsNone(citation.page_index)
            self.assertEqual((citation.line_start, citation.line_end), (2, 2))
        _, prompt = llm.build_answer_prompts("grapple", [hit], answer_lang="en")
        self.assertIn(marker, prompt)
        self.assertNotIn("p.None", prompt)

    def test_long_multilingual_blocks_keep_exact_offsets_and_section_metadata(self):
        text = "# Правила\r\n" + ("Захоплення — grapple — захват. " * 100) + "\r\n"
        result = ingest.ingest_document(text.encode(), domain="dnd-5e", doc_id="rules",
                                         format="md")
        self.assertGreater(len(result.chunks), 2)
        for chunk in result.chunks:
            self.assertEqual(text[chunk["char_start"]:chunk["char_end"]], chunk["text"])
            self.assertIsNone(chunk["page_label"])
            self.assertEqual(chunk["section_path"], ["Правила"])
            self.assertIn(chunk["line_start"], (1, 2))
            self.assertEqual(chunk["line_end"], chunk["line_start"])

    def test_forged_line_markers_are_neutralized(self):
        self.assertFalse(citations.MARKER.search(citations.neutralize("[other, lines.1-2]")))

    def test_pageless_system_policy_and_prompt_version_match_the_actual_locators(self):
        from basilisk.adapters.dnd5e import ADAPTER
        from basilisk.api import ExecutionContext, Ports
        from tests.test_api import Recorder

        hit = {"id": "line", "text": "A grapple rule.", "score": 1.0,
               "metadata": {"sourcebook": "rules", "page": None,
                            "line_start": 1, "line_end": 1}}

        class Capture(Recorder):
            def complete(self, system_prompt, user_prompt):
                self.system_prompt = system_prompt
                return "A grapple rule. [rules, lines.1-1]"

        engine = RagEngine(ports=Ports(fanout_fn=lambda *a, **kw: [hit],
                                       query_lang_detect_fn=lambda q: "en"))
        for streaming in (False, True):
            provider = Capture()
            req = AskRequest(query="grapple", use_intent=False)
            if streaming:
                result = list(engine.ask_stream(req, Credentials(), provider,
                              context=ExecutionContext.local()))[-1].result
            else:
                result = engine.ask(req, Credentials(), provider, context=ExecutionContext.local())
            self.assertIn("[book, lines.start-end]", provider.system_prompt)
            self.assertNotIn("End with Sources: [book, p.].", provider.system_prompt)
            self.assertEqual(result.diagnostics.prompt_version,
                             llm.prompt_version(ADAPTER, pageless=True))
            self.assertNotEqual(result.diagnostics.prompt_version, llm.prompt_version(ADAPTER))
