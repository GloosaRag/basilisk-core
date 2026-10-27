"""Fan-out without empty slots (TZ C6.6, audit CORE-44).

A language group with fewer chunks than its share used to leave those
slots empty: k=10 over a 2-chunk EN book and a big RU book returned 7
hits. The exhausted group's slots now go to the groups that filled
theirs; the output still never exceeds the width. All stubs, no models.
"""

import unittest
from unittest.mock import patch

from basilisk import retrieve

UA_QUERY = "Які підкласи є у жерця"
MAPPING = {("uk", "en"): "EN QUERY", ("uk", "ru"): "RU QUERY",
           ("uk", "de"): "DE QUERY"}


class Stub:
    def translate(self, text, src, tgt):
        return MAPPING[(src, tgt)]


def hits(prefix, n, book):
    return [{"id": f"{prefix}{i}", "text": "t", "score": 1.0 - i / 100,
             "metadata": {"sourcebook": book, "page": i}} for i in range(n)]


def recorder(pool):
    calls = []

    def fn(query, k=5, system=None, sourcebooks=None, content_only=False):
        calls.append((tuple(sourcebooks), k))
        return pool[tuple(sourcebooks)][:k]
    return fn, calls


def fanout(pool, lang_map, k=10):
    fn, calls = recorder(pool)
    with patch.object(retrieve, "_sourcebooks", return_value=list(lang_map)):
        out = retrieve.fanout_search(
            UA_QUERY, k=k, sourcebooks=None, search_fn=fn, translator=Stub(),
            lang_map=dict(lang_map), detect_fn=lambda q: "uk")
    return out, calls


class RefillTest(unittest.TestCase):
    def test_exhausted_group_hands_its_slots_to_the_other(self):
        out, calls = fanout({("en1",): hits("e", 2, "en1"),
                             ("ru1",): hits("r", 20, "ru1")},
                            {"en1": "en", "ru1": "ru"})
        self.assertEqual(len(out), 10)
        self.assertEqual([h["id"] for h in out],
                         ["e0", "r0", "e1", "r1", "r2", "r3", "r4", "r5",
                          "r6", "r7"])
        # Equal split first; only the group that filled is asked again.
        self.assertEqual(calls, [(("en1",), 5), (("ru1",), 5), (("ru1",), 8)])

    def test_slots_split_among_every_group_that_can_give(self):
        out, calls = fanout({("en1",): hits("e", 1, "en1"),
                             ("ru1",): hits("r", 20, "ru1"),
                             ("de1",): hits("d", 20, "de1")},
                            {"en1": "en", "ru1": "ru", "de1": "de"})
        self.assertEqual(len(out), 10)
        self.assertEqual(sum(h["id"][0] == "r" for h in out), 5)
        self.assertEqual(sum(h["id"][0] == "d" for h in out), 4)
        self.assertEqual(calls[:3], [(("en1",), 4), (("ru1",), 3), (("de1",), 3)])

    def test_small_corpus_returns_what_exists_and_stops(self):
        out, calls = fanout({("en1",): hits("e", 2, "en1"),
                             ("ru1",): hits("r", 3, "ru1")},
                            {"en1": "en", "ru1": "ru"})
        self.assertEqual(len(out), 5)
        self.assertEqual(len(calls), 2)  # both ran out: nothing to ask again

    def test_full_groups_are_not_searched_twice(self):
        _, calls = fanout({("en1",): hits("e", 20, "en1"),
                           ("ru1",): hits("r", 20, "ru1")},
                          {"en1": "en", "ru1": "ru"})
        self.assertEqual(calls, [(("en1",), 5), (("ru1",), 5)])

    def test_output_never_exceeds_width(self):
        for n_en in range(0, 12):
            out, _ = fanout({("en1",): hits("e", n_en, "en1"),
                             ("ru1",): hits("r", 20, "ru1")},
                            {"en1": "en", "ru1": "ru"}, k=7)
            with self.subTest(n_en=n_en):
                self.assertEqual(len(out), 7)
                self.assertEqual(len({h["id"] for h in out}), 7)


class RefillPureTest(unittest.TestCase):
    def test_nothing_missing(self):
        self.assertEqual(retrieve.refill([5, 5], [5, 5], 10), [])

    def test_nobody_can_give(self):
        self.assertEqual(retrieve.refill([5, 5], [2, 3], 10), [])

    def test_deficit_goes_to_full_groups_only(self):
        self.assertEqual(retrieve.refill([4, 3, 3], [1, 3, 3], 10), [4, 5, 4])

    def test_zero_share_groups_get_nothing(self):
        self.assertEqual(retrieve.refill([1, 1, 0], [0, 1, 0], 2), [1, 2, 0])


if __name__ == "__main__":
    unittest.main()
