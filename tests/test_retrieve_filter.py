"""One filter through every retrieval mode (TZ C6.3, audit CORE-13).

Fan-out and per-book searches call an inner search several times; each
inner call must carry the same domain and content_only, limited only in
its books. Recording fakes — no index, no models.
"""

import inspect
import unittest
from unittest.mock import patch

from basilisk import retrieve
from basilisk.retrieve import Filter


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, query, k=5, **kw):
        self.calls.append(kw)
        return [{"id": f"{kw['sourcebooks']}-{len(self.calls)}", "text": "t",
                 "metadata": {}, "score": 1.0, "page": 1}]


class FilterTest(unittest.TestCase):
    def test_kwargs_match_the_search_signatures(self):
        for fn in (retrieve.search, retrieve.hybrid_search):
            params = inspect.signature(fn).parameters
            self.assertTrue(set(Filter("d").kwargs()) <= set(params), fn)

    def test_narrow_keeps_everything_but_the_books(self):
        flt = Filter("dnd-5e", None, content_only=True)
        self.assertEqual(flt.narrow(["srd51"]),
                         Filter("dnd-5e", ["srd51"], True))
        self.assertIsNone(flt.sourcebooks)


class PerBookParityTest(unittest.TestCase):
    def run_per_book(self, books):
        rec = Recorder()
        with patch.object(retrieve, "_sourcebooks", return_value=books), \
                patch.object(retrieve, "hybrid_search", rec):
            retrieve.per_book_search("q", k=2, system="dnd-5e",
                                     content_only=True)
        return rec.calls

    def test_single_book_keeps_content_only(self):
        # Regression: this branch used to drop content_only.
        calls = self.run_per_book(["srd51"])
        self.assertEqual(calls, [{"system": "dnd-5e", "sourcebooks": ["srd51"],
                                  "content_only": True}])

    def test_every_book_gets_the_same_filter(self):
        calls = self.run_per_book(["srd51", "phb_ru"])
        self.assertEqual([c["sourcebooks"] for c in calls], [["srd51"], ["phb_ru"]])
        self.assertTrue(all(c["content_only"] and c["system"] == "dnd-5e"
                            for c in calls))


class FanoutParityTest(unittest.TestCase):
    BOOKS = ["srd51", "phb_ru"]
    LANGS = {"srd51": "en", "phb_ru": "ru"}

    def run_fanout(self, detect, translate):
        rec = Recorder()
        tr = type("T", (), {"translate": staticmethod(translate)})()
        with patch.object(retrieve, "_sourcebooks", return_value=self.BOOKS):
            retrieve.fanout_search("як захопити", k=4, system="dnd-5e",
                                   content_only=True, search_fn=rec,
                                   translator=tr, lang_map=self.LANGS,
                                   detect_fn=detect)
        return rec.calls

    def assert_filtered(self, calls):
        self.assertTrue(calls)
        for c in calls:
            self.assertEqual(c["system"], "dnd-5e")
            self.assertTrue(c["content_only"])
            self.assertTrue(set(c["sourcebooks"]) <= set(self.BOOKS))

    def test_undetected_language_path(self):
        self.assert_filtered(self.run_fanout(lambda q: None,
                                             lambda t, s, d: t))

    def test_translation_adds_nothing_path(self):
        self.assert_filtered(self.run_fanout(lambda q: "uk",
                                             lambda t, s, d: t))

    def test_translated_fanout_path(self):
        calls = self.run_fanout(lambda q: "uk", lambda t, s, d: f"{d}:{t}")
        self.assert_filtered(calls)
        self.assertEqual(sorted(tuple(c["sourcebooks"]) for c in calls),
                         [("phb_ru",), ("srd51",)])


if __name__ == "__main__":
    unittest.main()
