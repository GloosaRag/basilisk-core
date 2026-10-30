"""List semantics and fidelity warnings, without guessed Word numbering."""

from __future__ import annotations

import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from basilisk import index, parsers, settings
from basilisk.api import IngestRequest, RagEngine, parse_document
from tests.test_document_parsers import W, docx_bytes
from tests.test_documents_api import fake_encode, in_notebook


class DocxListTest(unittest.TestCase):
    def test_explicit_numbering_preserves_list_kind_text_and_offsets(self):
        body = (f'<w:document xmlns:w="{W}"><w:body>'
            '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="2"/>'
            '</w:numPr></w:pPr><w:r><w:t>Їжак — Ёж — Reader</w:t></w:r></w:p>'
            '</w:body></w:document>')
        parsed = parse_document(docx_bytes(body), format="docx")
        block, = parsed.blocks
        self.assertEqual(block.kind, "list")
        self.assertEqual(block.text, "Їжак — Ёж — Reader")
        self.assertEqual(parsed.text[block.char_start:block.char_end], block.text)
        self.assertIn("DOCX_LIST_LABELS_UNRESOLVED", parsed.warnings)

    def test_style_numbering_is_honest_about_missing_style_resolution(self):
        body = (f'<w:document xmlns:w="{W}"><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="ListNumber"/></w:pPr>'
            '<w:r><w:t>Second item</w:t></w:r></w:p></w:body></w:document>')
        parsed = parse_document(docx_bytes(body), format="docx")
        self.assertIn("DOCX_LIST_LABELS_UNRESOLVED", parsed.warnings)
        self.assertEqual(parsed.blocks[0].kind, "list")

    def test_disabled_numbering_is_an_ordinary_paragraph(self):
        body = (f'<w:document xmlns:w="{W}"><w:body>'
            '<w:p><w:pPr><w:numPr><w:numId w:val="0"/></w:numPr></w:pPr>'
            '<w:r><w:t>Plain text</w:t></w:r></w:p></w:body></w:document>')
        parsed = parse_document(docx_bytes(body), format="docx")
        self.assertEqual(parsed.blocks[0].kind, "paragraph")
        self.assertNotIn("DOCX_LIST_LABELS_UNRESOLVED", parsed.warnings)

    def test_numbered_heading_and_cell_list_report_label_loss(self):
        body = (f'<w:document xmlns:w="{W}"><w:body><w:p><w:pPr>'
            '<w:pStyle w:val="Heading1"/><w:numPr><w:numId w:val="1"/></w:numPr>'
            '</w:pPr><w:r><w:t>Chapter</w:t></w:r></w:p><w:tbl><w:tr><w:tc>'
            '<w:p><w:pPr><w:numPr><w:numId w:val="2"/></w:numPr></w:pPr>'
            '<w:r><w:t>Cell item</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '</w:body></w:document>')
        parsed = parse_document(docx_bytes(body), format="docx")
        self.assertEqual(parsed.blocks[0].kind, "heading")
        self.assertEqual(parsed.blocks[1].cells, ("Cell item",))
        self.assertIn("DOCX_LIST_LABELS_UNRESOLVED", parsed.warnings)

    def test_new_parser_version_rebuilds_core_manifest_once_without_text_drift(self):
        payload = docx_bytes()
        with TemporaryDirectory() as tmp, \
                settings.override(settings.Settings(data_dir=Path(tmp))), \
                patch.object(index, "load_encoder", return_value=(fake_encode, fake_encode)), \
                patch.object(index, "detect_book_language", return_value="en"), \
                patch.object(index, "ensure_translation_packs", return_value={}):
            engine = RagEngine()
            req = IngestRequest(notebook="nb-1", format="docx")
            ctx = in_notebook("nb-1")
            with patch.dict(parsers._VERSIONS, {"docx": "docx-xml-1"}):
                old = engine.ingest(req, payload, context=ctx)
            updated = engine.ingest(req, payload, context=ctx)
            duplicate = engine.ingest(req, payload, context=ctx)
        self.assertEqual(old.doc_id, updated.doc_id)
        self.assertEqual(updated.parser_version, "docx-xml-2")
        self.assertEqual(old.chunks, updated.chunks)
        self.assertTrue(updated.created)
        self.assertFalse(duplicate.created)

    def test_inherited_numbering_in_custom_style_or_heading_cannot_be_silent(self):
        for style in ("CustomRuleSteps", "Heading1"):
            body = (f'<w:document xmlns:w="{W}"><w:body><w:p><w:pPr>'
                f'<w:pStyle w:val="{style}"/></w:pPr><w:r><w:t>Visible text</w:t>'
                '</w:r></w:p></w:body></w:document>')
            out = BytesIO()
            with ZipFile(BytesIO(docx_bytes(body))) as source, ZipFile(out, "w") as z:
                for name in source.namelist():
                    z.writestr(name, source.read(name))
                z.writestr("word/styles.xml", f'<w:styles xmlns:w="{W}">'
                    f'<w:style w:type="paragraph" w:styleId="{style}"><w:pPr>'
                    '<w:numPr><w:numId w:val="1"/></w:numPr></w:pPr>'
                    '</w:style></w:styles>')
                z.writestr("word/numbering.xml", f'<w:numbering xmlns:w="{W}">'
                    '<w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0">'
                    '<w:start w:val="1"/><w:numFmt w:val="decimal"/>'
                    '<w:lvlText w:val="%1."/></w:lvl></w:abstractNum>'
                    '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>'
                    '</w:numbering>')
            parsed = parse_document(out.getvalue(), format="docx")
            self.assertEqual(parsed.text, "Visible text")
            self.assertIn("DOCX_STYLE_INHERITANCE_UNRESOLVED", parsed.warnings)
            self.assertIn("DOCX_NUMBERING_DEFINITIONS_UNRESOLVED", parsed.warnings)


if __name__ == "__main__":
    unittest.main()
