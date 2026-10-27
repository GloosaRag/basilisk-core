"""Notebook isolation (TZ A4.3).

Every row belongs to one notebook or, without `notebook` metadata, to the
shared library. A notebook query sees only its own rows — never the
library, never another notebook — in every retrieval mode; the store
cannot be queried without saying which scope (keyword with no default).
Real ExactStore in memory; fake encoder; no models.
"""

import unittest
from unittest import mock

import numpy as np

from basilisk import index, pipeline, retrieve
from basilisk.api import (
    AuthorizedCorpus,
    ExecutionContext,
    Ports,
    RagEngine,
    SearchRequest,
)
from basilisk.retrieve import Filter
from basilisk.store import ExactStore, Row

DIM = 8


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def enc(texts):
    return np.array([unit(len(t)) for t in texts])


def make_store() -> ExactStore:
    """Two library books, two notebooks with one source each; every text
    carries 'grapple' so BM25 has signal everywhere."""
    specs = [(None, "srd51"), (None, "phb"), ("nb-a", "doc-a"), ("nb-b", "doc-b")]
    rows = []
    for notebook, book in specs:
        for i in range(3):
            meta = {"system": "dnd-5e", "sourcebook": book, "page": i,
                    "page_type": "Content", "lang": "en"}
            if notebook is not None:
                meta["notebook"] = notebook
            rows.append(Row(f"{book}-{i}", f"{book} grapple rule {i}", meta))
    vectors = np.array([unit(i) for i in range(len(rows))])
    return ExactStore("test-build", vectors, rows)


class StorePortTest(unittest.TestCase):
    def setUp(self):
        self.st = make_store()
        self.q = unit(99)

    def books(self, hits):
        return {h["metadata"]["sourcebook"] for h in hits}

    def test_scope_is_a_required_keyword(self):
        with self.assertRaises(TypeError):
            self.st.mask(system=None, sourcebooks=None, content_only=False)
        with self.assertRaises(TypeError):
            self.st.search(self.q, system=None, sourcebooks=None,
                           content_only=False, k=5)
        with self.assertRaises(TypeError):
            self.st.lexical_pool(system=None, sourcebooks=None, content_only=False)
        with self.assertRaises(TypeError):
            self.st.sourcebooks(None)

    def test_library_scope_never_returns_notebook_rows(self):
        hits = self.st.search(self.q, notebook=None, system=None,
                              sourcebooks=None, content_only=False, k=50)
        self.assertEqual(self.books(hits), {"srd51", "phb"})
        self.assertEqual(self.st.sourcebooks(None, notebook=None), ["srd51", "phb"])

    def test_notebook_sees_only_its_own_rows(self):
        for nb, book in (("nb-a", "doc-a"), ("nb-b", "doc-b")):
            hits = self.st.search(self.q, notebook=nb, system=None,
                                  sourcebooks=None, content_only=False, k=50)
            self.assertEqual(self.books(hits), {book}, nb)
            pool, ids = self.st.lexical_pool(notebook=nb, system=None,
                                             sourcebooks=None, content_only=False)
            self.assertEqual({c["sourcebook"] for c in pool}, {book}, nb)
            self.assertEqual(len(pool), len(ids))
            self.assertEqual(self.st.sourcebooks(None, notebook=nb), [book])

    def test_naming_another_notebooks_source_is_an_honest_empty(self):
        hits = self.st.search(self.q, notebook="nb-a", system=None,
                              sourcebooks=["doc-b", "srd51"],
                              content_only=False, k=50)
        self.assertEqual(hits, [])

    def test_unknown_notebook_is_empty_not_everything(self):
        hits = self.st.search(self.q, notebook="nb-missing", system=None,
                              sourcebooks=None, content_only=False, k=50)
        self.assertEqual(hits, [])
        self.assertEqual(self.st.sourcebooks(None, notebook="nb-missing"), [])


class FilterTest(unittest.TestCase):
    def test_library_filter_keeps_the_old_keyword_set(self):
        self.assertNotIn("notebook", Filter("d").kwargs())

    def test_notebook_filter_forwards_and_survives_narrowing(self):
        flt = Filter("d", None, False, "nb-a").narrow(["doc-a"])
        self.assertEqual(flt.kwargs()["notebook"], "nb-a")

    def test_search_fn_without_notebook_fails_loudly_on_a_notebook_query(self):
        def legacy_fn(query, k=5, system=None, sourcebooks=None,
                      content_only=False):
            return []

        with mock.patch.object(retrieve, "_sourcebooks",
                               lambda system=None, notebook=None: ["doc-a"]), \
                self.assertRaises(TypeError):
            retrieve.fanout_search("grapple", k=3, system="dnd-5e",
                                   search_fn=legacy_fn, detect_fn=lambda q: None,
                                   notebook="nb-a")


class RetrievalModesTest(unittest.TestCase):
    def setUp(self):
        st = make_store()
        retrieve._BM25_CACHE.clear()
        self.patches = [
            mock.patch.object(retrieve, "open_index", lambda: st),
            mock.patch.object(index, "load_encoder", lambda name=None: (enc, enc)),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        retrieve._BM25_CACHE.clear()

    def modes(self, notebook):
        no_lang = {"detect_fn": lambda q: None}
        return {
            "search": lambda: retrieve.search("grapple", k=20, notebook=notebook),
            "hybrid": lambda: retrieve.hybrid_search("grapple", k=20,
                                                     notebook=notebook),
            "per_book": lambda: retrieve.per_book_search("grapple", k=20,
                                                         notebook=notebook),
            "fanout": lambda: retrieve.fanout_search("grapple", k=20,
                                                     notebook=notebook, **no_lang),
            "pipeline": lambda: pipeline.retrieve(
                "grapple", pipeline.QueryOptions(
                    k=20, notebook=notebook, use_intent=False,
                    query_lang_detect_fn=lambda q: None)).hits,
        }

    def test_every_mode_stays_inside_the_scope(self):
        expected = {None: {"srd51", "phb"}, "nb-a": {"doc-a"},
                    "nb-b": {"doc-b"}, "nb-missing": set()}
        for notebook, books in expected.items():
            for name, run in self.modes(notebook).items():
                with self.subTest(notebook=notebook, mode=name):
                    got = {h["metadata"]["sourcebook"] for h in run()}
                    self.assertEqual(got, books)

    def test_bm25_pools_are_cached_per_notebook(self):
        # A warm pool of one scope must never be served to another.
        def books(notebook):
            _, pool, _ = retrieve._bm25_for_system("dnd-5e", notebook=notebook)
            return {c["sourcebook"] for c in pool}

        for _ in range(2):  # second round: from the cache
            self.assertEqual(books("nb-a"), {"doc-a"})
            self.assertEqual(books("nb-b"), {"doc-b"})
            self.assertEqual(books(None), {"srd51", "phb"})


class FacadeTest(unittest.TestCase):
    def test_notebook_reaches_retrieval(self):
        seen = []

        def fanout(query, **kw):
            seen.append(kw.get("notebook"))
            return []

        eng = RagEngine(ports=Ports(fanout_fn=fanout,
                                    query_lang_detect_fn=lambda q: None))
        eng.search(SearchRequest(query="grapple", notebook="nb-a",
                                 use_intent=False),
                   context=ExecutionContext.local(
                       AuthorizedCorpus.of_notebook("nb-a")))
        eng.search(SearchRequest(query="grapple", use_intent=False),
                   context=ExecutionContext.local())
        self.assertEqual(seen, ["nb-a", None])

    def test_notebook_id_is_validated_at_the_boundary(self):
        for bad in ("", "../nb", "a b", "nb/1", "-x", "x" * 65):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SearchRequest(query="grapple", notebook=bad)
        SearchRequest(query="grapple",
                      notebook="018f6c1e-7b2a-7c3d-9e4f-0a1b2c3d4e5f")


if __name__ == "__main__":
    unittest.main()
