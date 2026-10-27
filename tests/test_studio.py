"""Briefing of a notebook (TZ A8.1): passages spread over every source,
answered on the grounded path. Temp index, fake encoder and provider."""

import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from basilisk import index, retrieve, settings, store
from basilisk.api import (
    AuthorizedCorpus,
    BriefRequest,
    ExecutionContext,
    IngestRequest,
    MissingCredentialsError,
    RagEngine,
    UnknownDomainError,
)
from basilisk.credentials import Credentials
from basilisk.settings import Settings
from basilisk.studio import BRIEFING_TASK, briefing_passages, spread
from tests.test_documents_api import RULE, fake_encode, pdf_bytes

LIBRARY = ExecutionContext.local()


def in_notebook(notebook):
    return ExecutionContext.local(AuthorizedCorpus.of_notebook(notebook))


class Provider:
    """Cites the first passage header it finds in the CONTEXT."""

    model = "fake"

    def __init__(self):
        self.prompts = []

    def complete(self, system_prompt, user_prompt):
        self.prompts.append(user_prompt)
        marker = re.search(r"\[[^\]]+, p\.[^\]]+\]", user_prompt).group(0)
        return f"## Overview\n- Grappling rules {marker}"


class PureTest(unittest.TestCase):
    def test_spread_covers_first_and_last(self):
        self.assertEqual(spread(10, 3)[0], 0)
        self.assertEqual(spread(10, 3)[-1], 9)
        self.assertEqual(len(spread(10, 3)), 3)
        self.assertEqual(spread(3, 10), [0, 1, 2])
        self.assertEqual(spread(5, 1), [0])
        self.assertEqual(spread(0, 3), [])

    def test_each_document_gets_an_equal_share(self):
        pool = ([{"text": f"a{i}", "sourcebook": "a"} for i in range(10)]
                + [{"text": f"b{i}", "sourcebook": "b"} for i in range(2)])
        ids = [c["text"] for c in pool]
        hits = briefing_passages(pool, ids, 4)
        self.assertEqual([h["id"] for h in hits], ["a0", "a9", "b0", "b1"])
        self.assertEqual(briefing_passages([], [], 4), [])


class BriefTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for target, value in (
                ("load_encoder", lambda name=None: (fake_encode, fake_encode)),
                ("detect_book_language", lambda chunks, fn=None: "en"),
                ("ensure_translation_packs", lambda m, ensure_fn=None: {})):
            p = mock.patch.object(index, target, value)
            p.start()
            self.addCleanup(p.stop)
        ctx = settings.override(Settings(data_dir=Path(tmp.name) / "data"))
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        store.clear_cache()
        self.addCleanup(store.clear_cache)
        retrieve._BM25_CACHE.clear()
        self.eng = RagEngine()
        self.docs = [self.eng.ingest(IngestRequest(notebook="nb-1", title=t),
                                     pdf_bytes([RULE * n, RULE * n]), context=in_notebook("nb-1"))
                     for t, n in (("a.pdf", 4), ("b.pdf", 5))]
        self.eng.ingest(IngestRequest(notebook="nb-2"), pdf_bytes([RULE * 6]),
                        context=in_notebook("nb-2"))

    def test_briefing_cites_passages_from_every_source(self):
        p = Provider()
        res = self.eng.brief(BriefRequest(notebook="nb-1", max_passages=4),
                             Credentials(), provider=p, context=in_notebook("nb-1"))
        self.assertFalse(res.abstained)
        self.assertEqual(sorted(res.sources), sorted(d.doc_id for d in self.docs))
        self.assertEqual(res.passages, 4)
        self.assertIn(BRIEFING_TASK, p.prompts[0])
        self.assertEqual(len(res.citations), 1)
        self.assertEqual(res.invalid_citations, [])
        self.assertEqual(res.domain, "dnd-5e")
        self.assertTrue(res.text.startswith("## Overview"))

    def test_other_notebooks_and_narrowed_sources_stay_out(self):
        p = Provider()
        only = self.docs[0].doc_id
        res = self.eng.brief(BriefRequest(notebook="nb-1", sources=[only]),
                             Credentials(), provider=p, context=in_notebook("nb-1"))
        self.assertEqual(res.sources, [only])

    def test_nothing_to_brief_is_a_refusal_without_a_call(self):
        p = Provider()
        for req in (BriefRequest(notebook="nb-empty"),
                    BriefRequest(notebook="nb-1", sources=[])):
            res = self.eng.brief(req, Credentials(), provider=p,
                                 context=in_notebook(req.notebook))
            self.assertTrue(res.abstained)
            self.assertEqual(res.passages, 0)
        self.assertEqual(p.prompts, [])

    def test_request_errors(self):
        with self.assertRaises(MissingCredentialsError):
            self.eng.brief(BriefRequest(notebook="nb-1"), Credentials(),
                           context=in_notebook("nb-1"))
        with self.assertRaises(UnknownDomainError):
            self.eng.brief(BriefRequest(notebook="nb-1", domain="all"),
                           Credentials(), provider=Provider(), context=in_notebook("nb-1"))


if __name__ == "__main__":
    unittest.main()
