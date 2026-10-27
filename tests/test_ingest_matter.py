"""Matter scan during ingest (TZ C4.3, C4.4; audit CORE-60, CORE-61).

Real tiny PDFs built with PyMuPDF in a temp dir; the Jev judge is faked —
no network, no key.
"""

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pymupdf

from basilisk import decide, ingest
from basilisk.decide import boundary_ranges

RULES = ("Grappling. When you want to grab a creature or wrestle with it, "
         "you can use the Attack action to make a special melee attack. ") * 4


def make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=9)
    doc.save(path)
    doc.close()
    return path


class BoundaryRangesTest(unittest.TestCase):
    def test_no_page_is_scanned_twice_and_caps_hold(self):
        for n in range(0, 40):
            front, back = boundary_ranges(n, cap=10)
            pages = [*front, *back]
            self.assertEqual(len(pages), len(set(pages)), n)
            self.assertTrue(all(0 <= p < n for p in pages), n)
            self.assertLessEqual(len(front), 10)
            self.assertLessEqual(len(back), 10)

    def test_long_book_scans_both_ends(self):
        front, back = boundary_ranges(100, cap=10)
        self.assertEqual(list(front), list(range(10)))
        self.assertEqual(list(back), list(range(99, 89, -1)))

    def test_short_book_splits_at_the_middle(self):
        front, back = boundary_ranges(5, cap=10)
        self.assertEqual((list(front), list(back)), ([0, 1, 2], [4, 3]))


class JudgeCallsTest(unittest.TestCase):
    def test_each_page_is_judged_once(self):
        judged = []
        lock = threading.Lock()

        def system_one(state, questions, model=None):
            with lock:
                judged.append(state["page"])
            answer = SimpleNamespace(choice="Title", confidence=0.9)
            return SimpleNamespace(answers={"page_type": answer}, usage=None)

        client = SimpleNamespace(system_one=system_one)
        with mock.patch.object(decide, "_client", return_value=client):
            decide.scan_matter_boundaries(lambda n: "text", 7, cap=10)
        self.assertEqual(sorted(judged), list(range(7)))


class ParsePdfMatterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pdf = make_pdf(Path(tmp.name) / "book.pdf",
                            ["Legal Information. Creative Commons license. " * 3,
                             RULES, RULES])

    def test_default_never_calls_the_judge_even_with_a_key(self):
        with mock.patch.object(decide, "scan_matter_boundaries") as judge:
            chunks = ingest.parse_pdf(self.pdf, system="dnd-5e", sourcebook="b",
                                      jev_api_key="fake-key-for-tests")
        judge.assert_not_called()
        self.assertTrue(chunks)

    def test_the_judge_gets_strings_read_in_the_calling_thread(self):
        seen = {}

        def fake_scan(get_text, n_pages, **kw):
            seen["owner"] = getattr(get_text, "__self__", None)
            # The real scan reads from worker threads: plain strings only.
            with ThreadPoolExecutor(2) as pool:
                seen["texts"] = list(pool.map(get_text, range(n_pages)))
            return {0: {"page_type": "Legal", "confidence": 0.9}}

        with mock.patch.object(decide, "scan_matter_boundaries", fake_scan):
            chunks = ingest.parse_pdf(self.pdf, system="dnd-5e", sourcebook="b",
                                      matter_judge=True,
                                      jev_api_key="fake-key-for-tests")
        self.assertIsInstance(seen["owner"], dict)
        self.assertIn("Legal Information", seen["texts"][0])
        self.assertTrue(all(isinstance(t, str) for t in seen["texts"]))
        self.assertEqual({c["page_type"] for c in chunks if c["page"] == 0},
                         {"Legal"})

    def test_a_failing_judge_falls_back_to_the_rules(self):
        with mock.patch.object(decide, "scan_matter_boundaries",
                               side_effect=RuntimeError("401")):
            chunks = ingest.parse_pdf(self.pdf, system="dnd-5e", sourcebook="b",
                                      matter_judge=True)
        self.assertTrue(chunks)
        self.assertTrue(all("page_type" in c for c in chunks))


if __name__ == "__main__":
    unittest.main()
