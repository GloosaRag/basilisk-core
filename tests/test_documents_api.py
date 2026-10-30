"""RagEngine.ingest / list_documents / delete_document (TZ A10.1).

End to end through the facade: real PDF bytes -> parse -> index build ->
search in the notebook -> delete. Temp data dir, fake encoder, no models,
no network.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf
from pydantic import ValidationError

from basilisk import index, ingest, retrieve, settings, store
from basilisk.api import (
    AuthorizedCorpus,
    CancelledError,
    CancelToken,
    DocumentNotFoundError,
    EmptyDocumentError,
    ExecutionContext,
    IndexNotReadyError,
    IngestError,
    IngestRequest,
    Ports,
    RagEngine,
    ScannedDocumentError,
    SearchRequest,
    UnknownDomainError,
    UnsupportedDocumentError,
)
from basilisk.settings import Settings

LIBRARY = ExecutionContext.local()


def in_notebook(notebook):
    return ExecutionContext.local(AuthorizedCorpus.of_notebook(notebook))

DIM = 8
RULE = ("A creature that is grappled has its speed reduced to zero, and it "
        "can use its action to escape the grapple with an Athletics check. ")


def fake_encode(texts):
    out = []
    for t in texts:
        rng = np.random.default_rng(sum(map(ord, t)))
        v = rng.standard_normal(DIM).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return np.array(out).reshape(len(texts), DIM)


def pdf_bytes(pages: list[str], ocr: tuple[int, ...] = ()) -> bytes:
    doc = pymupdf.open()
    for i, text in enumerate(pages):
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=9,
                                render_mode=3 if i in ocr else 0)
    data = doc.tobytes()
    doc.close()
    return data


class DocumentsApiTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Settings(data_dir=Path(tmp.name) / "data")
        for target, value in (
                ("load_encoder", lambda name=None: (fake_encode, fake_encode)),
                ("detect_book_language", lambda chunks, fn=None: "en"),
                ("ensure_translation_packs", lambda m, ensure_fn=None: {})):
            p = mock.patch.object(index, target, value)
            p.start()
            self.addCleanup(p.stop)
        ctx = settings.override(self.s)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        store.clear_cache()
        self.addCleanup(store.clear_cache)
        retrieve._BM25_CACHE.clear()
        self.addCleanup(retrieve._BM25_CACHE.clear)
        self.eng = RagEngine(ports=Ports(query_lang_detect_fn=lambda q: None))
        self.pdf = pdf_bytes([RULE * 4, RULE * 3])

    def upload(self, data=None, notebook="nb-1", **kw):
        stages = []
        doc = self.eng.ingest(IngestRequest(notebook=notebook, **kw),
                              self.pdf if data is None else data,
                              progress=stages.append, context=in_notebook(notebook))
        return doc, stages

    def sources(self, notebook):
        res = self.eng.search(SearchRequest(query="grapple", notebook=notebook,
                                            use_intent=False, k=10), context=in_notebook(notebook))
        return {h.source for h in res.hits}

    def test_upload_is_searchable_only_in_its_notebook(self):
        doc, stages = self.upload(title="Grapple notes.pdf")
        self.assertEqual(stages, ["parsing", "embedding", "ready"])
        self.assertTrue(doc.created)
        self.assertEqual((doc.notebook, doc.domain, doc.title, doc.pages, doc.lang),
                         ("nb-1", "dnd-5e", "Grapple notes.pdf", 2, "en"))
        self.assertTrue(doc.doc_id.startswith("doc-"))
        self.assertGreater(doc.chunks, 0)
        self.assertEqual(self.sources("nb-1"), {doc.doc_id})
        self.assertEqual(self.sources("nb-2"), set())
        self.assertEqual(self.eng.list_documents(context=in_notebook("nb-1")), [doc.model_copy(
            update={"created": False})])

    def test_provenance_is_exposed_for_an_upload(self):
        doc, _ = self.upload(notebook="nb-9")
        self.assertEqual(doc.source_version, doc.sha256)
        self.assertEqual(doc.parser_version, ingest.PARSER_VERSION)
        self.assertEqual(doc.chunker_version, "chars-800-120")
        self.assertIsNone(doc.edition)
        self.assertEqual(doc.acl_scope, "notebook:nb-9")

    def test_old_manifest_entry_loads_with_defaults(self):
        old = index._document("old-doc", {"sha256": "abc", "chunks": 2,
                                          "lang": "en"})
        self.assertEqual(old.source_version, "abc")
        self.assertIsNone(old.parser_version)
        self.assertIsNone(old.chunker_version)
        self.assertIsNone(old.edition)

    def test_re_upload_of_the_same_bytes_does_nothing(self):
        first, _ = self.upload()
        with mock.patch.object(ingest, "ingest_document",
                               side_effect=AssertionError("parsed again")):
            again, stages = self.upload()
        self.assertFalse(again.created)
        self.assertEqual(again.doc_id, first.doc_id)
        self.assertEqual(stages, [])
        self.assertEqual(len(self.eng.list_documents(context=in_notebook("nb-1"))), 1)

    def test_re_upload_after_a_chunker_change_rebuilds_it(self):
        """P02.M01.S02.T03: same bytes, another manifest -> rebuilt in
        place, one document, the new version recorded."""
        first, _ = self.upload()
        with mock.patch.object(ingest, "chunker_version",
                               return_value="recursive-v9"):
            again, stages = self.upload()
        self.assertTrue(again.created)
        self.assertEqual(again.doc_id, first.doc_id)
        self.assertEqual(stages, ["parsing", "embedding", "ready"])
        (doc,) = self.eng.list_documents(context=in_notebook("nb-1"))
        self.assertEqual(doc.chunker_version, "recursive-v9")

    def test_same_bytes_in_two_notebooks_are_two_documents(self):
        a, _ = self.upload(notebook="nb-1")
        b, _ = self.upload(notebook="nb-2")
        self.assertNotEqual(a.doc_id, b.doc_id)
        self.eng.delete_document(a.doc_id, context=in_notebook("nb-1"))
        self.assertEqual(self.sources("nb-2"), {b.doc_id})

    def test_delete_is_scoped_to_the_notebook(self):
        doc, _ = self.upload()
        with self.assertRaises(DocumentNotFoundError):
            self.eng.delete_document(doc.doc_id, context=in_notebook("nb-2"))
        self.assertEqual(self.sources("nb-1"), {doc.doc_id})
        self.eng.delete_document(doc.doc_id, context=in_notebook("nb-1"))
        self.assertEqual(self.sources("nb-1"), set())
        self.assertEqual(self.eng.list_documents(context=in_notebook("nb-1")), [])
        with self.assertRaises(DocumentNotFoundError) as cm:
            self.eng.delete_document(doc.doc_id, context=in_notebook("nb-1"))
        self.assertEqual(cm.exception.code, "DOCUMENT_NOT_FOUND")

    def test_bad_documents_have_their_own_codes_and_leave_no_index(self):
        cases = [
            (b"PK\x03\x04 not a pdf", {}, UnsupportedDocumentError, "UNSUPPORTED_FORMAT"),
            (pdf_bytes(["", "tiny"]), {}, EmptyDocumentError, "EMPTY_DOCUMENT"),
            (pdf_bytes([RULE * 4] * 3, ocr=(0, 1)), {}, ScannedDocumentError,
             "SCANNED_DOCUMENT"),
            (self.pdf, {"domain": "all"}, UnknownDomainError, "UNKNOWN_DOMAIN"),
            (self.pdf, {"domain": "no-such"}, UnknownDomainError, "UNKNOWN_DOMAIN"),
        ]
        for data, kw, error, code in cases:
            with self.subTest(code=code, kw=kw), self.assertRaises(error) as cm:
                self.upload(data, **kw)
            self.assertEqual(cm.exception.code, code)
        self.assertFalse(self.s.meta_path.exists())

    def test_scanned_document_goes_in_when_allowed(self):
        doc, _ = self.upload(pdf_bytes([RULE * 4] * 3, ocr=(0, 1)),
                             allow_scanned=True)
        self.assertIn("PARTLY_SCANNED", doc.warnings)

    def test_cancelled_upload_changes_nothing(self):
        token = CancelToken()
        token.cancel()
        with self.assertRaises(CancelledError):
            self.eng.ingest(IngestRequest(notebook="nb-1"), self.pdf, cancel=token,
                            context=in_notebook("nb-1"))
        self.assertFalse(self.s.meta_path.exists())

    def test_encoder_failure_is_an_ingest_error_and_keeps_the_index(self):
        self.upload()
        build = json.loads(self.s.meta_path.read_text())["build"]

        def boom(texts):
            raise RuntimeError("encoder down")

        with mock.patch.object(index, "load_encoder", lambda name=None: (boom, boom)), \
                self.assertRaises(IngestError):
            self.upload(pdf_bytes([RULE * 5]))
        self.assertEqual(json.loads(self.s.meta_path.read_text())["build"], build)

    def test_index_of_another_model_is_not_ready(self):
        self.upload()
        m = json.loads(self.s.meta_path.read_text())
        m["model"] = "other/model"
        self.s.meta_path.write_text(json.dumps(m))
        with self.assertRaises(IndexNotReadyError):
            self.upload(pdf_bytes([RULE * 5]))

    def test_notebook_ids_are_validated(self):
        with self.assertRaises(ValidationError):
            IngestRequest(notebook="../nb")
        with self.assertRaises(ValidationError):
            IngestRequest.model_validate({})  # an upload needs a notebook
        for call in (lambda: self.eng.list_documents(context=in_notebook("a b")),
                     lambda: self.eng.delete_document("doc-1", context=in_notebook("../nb"))):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
