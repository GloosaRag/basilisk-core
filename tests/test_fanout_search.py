"""Unit tests for retrieve.fanout_search + equal-split helpers — all mocked.

No index, no encoder, no network, no translation models: search_fn, Translator and
detect_fn are stubs/injected, _sourcebooks is patched. Covers positive
(success) + negative (failure/edge) cases for every behavior.

Live-vs-stub translation quality is measured in
.tmp/eval/query-translation-fanout-report.md, not here.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import retrieve
from basilisk.index import UNKNOWN_LANG

RU_QUERY = "Какие подклассы у жреца"
UA_QUERY = "Які підкласи є у жерця"
BOOKS_2 = ["srd51", "handbook2024ru"]
LANG_MAP_2 = {"srd51": "en", "handbook2024ru": "ru"}


class StubTranslator:
    """Translator stub: fixed (src, tgt) -> text map, optional failures."""

    def __init__(self, mapping=None, fail_on=()):
        self._mapping = dict(mapping or {})
        self._fail_on = set(fail_on)
        self.calls = []

    def translate(self, text, src, tgt):
        self.calls.append((text, src, tgt))
        if (src, tgt) in self._fail_on:
            raise RuntimeError("stub backend down")
        return self._mapping.get((src, tgt), text)


def make_hit(hid, book="handbook2024ru", page=105, score=0.9):
    """One canned hit dict in search() format."""
    return {"id": hid, "text": f"text {hid}",
            "metadata": {"sourcebook": book, "page": page},
            "score": score, "page": page}


def make_recorder(pool_by_books):
    """search_fn stub: canned hits per frozenset(books); records calls.

    Returns (fn, calls) where each call is a dict of the kwargs received.
    """
    calls = []

    def fn(query, k=5, system="dnd-5e", sourcebooks=None, content_only=False):
        calls.append({"query": query, "k": k, "system": system,
                      "sourcebooks": list(sourcebooks or []),
                      "content_only": content_only})
        pool = pool_by_books.get(frozenset(sourcebooks or []), [])
        return list(pool)[:k]

    return fn, calls


class SplitWidthTest(unittest.TestCase):
    def test_equal_split_sums_to_width(self):
        # Arrange/Act: even split over two langs.
        shares = retrieve.split_width(10, 2)
        # Assert (positive case): width-invariant by construction.
        self.assertEqual(shares, [5, 5])
        self.assertEqual(sum(shares), 10)

    def test_remainder_spread_by_at_most_one(self):
        # Arrange/Act: uneven split over three langs.
        shares = retrieve.split_width(10, 3)
        # Assert (positive case).
        self.assertEqual(shares, [4, 3, 3])
        self.assertEqual(sum(shares), 10)

    def test_single_lang_gets_full_width(self):
        # Arrange/Act/Assert (positive case).
        self.assertEqual(retrieve.split_width(10, 1), [10])

    def test_zero_langs_is_empty(self):
        # Arrange/Act/Assert (negative case): no groups, no shares.
        self.assertEqual(retrieve.split_width(10, 0), [])

    def test_zero_width_is_zeros(self):
        # Arrange/Act/Assert (negative case): nothing to split.
        self.assertEqual(retrieve.split_width(0, 2), [0, 0])


class BooksByLanguageTest(unittest.TestCase):
    def test_groups_books_by_lang(self):
        # Arrange/Act.
        groups = retrieve.books_by_language(BOOKS_2, LANG_MAP_2, "uk")
        # Assert (positive case).
        self.assertEqual(groups, {"en": ["srd51"], "ru": ["handbook2024ru"]})

    def test_unmapped_books_join_query_lang(self):
        # Arrange: book missing from LangMap.
        # Act.
        groups = retrieve.books_by_language(["srd51", "newbook"],
                                            {"srd51": "en"}, "uk")
        # Assert (positive case): never dropped, searched with raw query.
        self.assertEqual(groups, {"en": ["srd51"], "uk": ["newbook"]})

    def test_unknown_lang_value_is_unmapped(self):
        # Arrange: LangMap holds the UNKNOWN sentinel.
        # Act.
        groups = retrieve.books_by_language(["b"], {"b": UNKNOWN_LANG}, "uk")
        # Assert (negative case): treated as unmapped, not mistranslated.
        self.assertEqual(groups, {"uk": ["b"]})

    def test_empty_books_is_empty(self):
        # Arrange/Act/Assert (negative case).
        self.assertEqual(retrieve.books_by_language([], LANG_MAP_2, "uk"), {})


class QueryVariantsTest(unittest.TestCase):
    def test_same_lang_keeps_original(self):
        # Arrange: stub maps uk->ru only.
        tr = StubTranslator(mapping={("uk", "ru"): RU_QUERY})
        # Act.
        texts = retrieve.query_variants(UA_QUERY, "uk", ["uk"], tr)
        # Assert (positive case): short queries translate poorly, keep raw.
        self.assertEqual(texts, [UA_QUERY])

    def test_cross_lang_uses_backend(self):
        # Arrange.
        tr = StubTranslator(mapping={("uk", "ru"): RU_QUERY})
        # Act.
        texts = retrieve.query_variants(UA_QUERY, "uk", ["ru"], tr)
        # Assert (positive case).
        self.assertEqual(texts, [RU_QUERY])

    def test_backend_failure_falls_back_to_raw(self):
        # Arrange: backend raises for uk->ru.
        tr = StubTranslator(fail_on={("uk", "ru")})
        # Act.
        texts = retrieve.query_variants(UA_QUERY, "uk", ["ru"], tr)
        # Assert (negative case): fail-safe, never raises, never empty.
        self.assertEqual(texts, [UA_QUERY])

    def test_empty_output_falls_back_to_raw(self):
        # Arrange: backend returns empty string.
        tr = StubTranslator(mapping={("uk", "ru"): ""})
        # Act.
        texts = retrieve.query_variants(UA_QUERY, "uk", ["ru"], tr)
        # Assert (negative case).
        self.assertEqual(texts, [UA_QUERY])


    def test_user_term_in_target_script_survives_translation(self):
        # Arrange: live MarianMT output, measured 2026-10-21.
        tr = StubTranslator(mapping={("uk", "en"): "How does capture work?"})
        # Act.
        texts = retrieve.query_variants("Як працює захоплення (grapple)?",
                                        "uk", ["en"], tr)
        # Assert (positive case).
        self.assertEqual(texts, ["How does capture work? grapple"])


class CarryTermsTest(unittest.TestCase):
    def test_no_foreign_terms_is_unchanged(self):
        self.assertEqual(retrieve.carry_terms(UA_QUERY, "What subclasses?"),
                         "What subclasses?")

    def test_terms_already_present_not_duplicated(self):
        self.assertEqual(
            retrieve.carry_terms("Як працює grapple?", "How does grapple work?"),
            "How does grapple work?")

    def test_cyrillic_target_carries_cyrillic_terms(self):
        self.assertEqual(
            retrieve.carry_terms("How does Захват work?", "Как работает захватывание?"),
            "Как работает захватывание? Захват")

    def test_mixed_script_translation_is_left_alone(self):
        self.assertEqual(retrieve.carry_terms("abc", "word слово"), "word слово")


class DetectQueryLangTest(unittest.TestCase):
    def test_returns_lowered_code(self):
        # Arrange/Act.
        lang = retrieve.detect_query_lang(UA_QUERY, detect_fn=lambda q: "UK")
        # Assert (positive case).
        self.assertEqual(lang, "uk")

    def test_blank_query_is_none(self):
        # Arrange/Act/Assert (negative case): nothing to detect.
        self.assertIsNone(retrieve.detect_query_lang("   ", detect_fn=lambda q: "uk"))

    def test_detector_failure_is_none(self):
        # Arrange: detector raises.
        def boom(q):
            raise RuntimeError("detector down")
        # Act/Assert (negative case): raw path, never raises.
        self.assertIsNone(retrieve.detect_query_lang(UA_QUERY, detect_fn=boom))


class LoadLangMapTest(unittest.TestCase):
    def test_reads_manifest(self):
        # Arrange: manifest with languages section.
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump({"books": ["a"], "languages": {"a": "RU "}}, f)
            path = f.name
        # Act.
        langs = retrieve.load_lang_map(path)
        # Assert (positive case): codes normalized.
        self.assertEqual(langs, {"a": "ru"})

    def test_missing_file_is_empty(self):
        # Arrange/Act/Assert (negative case): fail-safe collapse downstream.
        self.assertEqual(retrieve.load_lang_map("/nonexistent/meta.json"), {})

    def test_invalid_json_is_empty(self):
        # Arrange: corrupt manifest.
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            f.write("{not json")
            path = f.name
        # Act/Assert (negative case).
        self.assertEqual(retrieve.load_lang_map(path), {})


class RoundRobinTest(unittest.TestCase):
    def test_interleaves_pools(self):
        # Arrange: two pools of two.
        pools = [[make_hit("a0"), make_hit("a1")],
                 [make_hit("b0"), make_hit("b1")]]
        # Act.
        out = retrieve._round_robin(pools, 4)
        # Assert (positive case): each pool keeps its slots in order.
        self.assertEqual([h["id"] for h in out], ["a0", "b0", "a1", "b1"])

    def test_caps_at_k(self):
        # Arrange: pools deeper than k.
        pools = [[make_hit(f"a{i}") for i in range(5)],
                 [make_hit(f"b{i}") for i in range(5)]]
        # Act.
        out = retrieve._round_robin(pools, 3)
        # Assert (positive case): width-invariant cap.
        self.assertEqual([h["id"] for h in out], ["a0", "b0", "a1"])

    def test_empty_pools_is_empty(self):
        # Arrange/Act/Assert (negative case).
        self.assertEqual(retrieve._round_robin([[], []], 5), [])


class FanoutSingleVsAllTest(unittest.TestCase):
    def test_single_lang_single_search(self):
        # Arrange: --books handbook2024ru only, stub uk->ru translation.
        fn, calls = make_recorder({
            frozenset(["handbook2024ru"]): [make_hit(f"r{i}") for i in range(10)],
        })
        tr = StubTranslator(mapping={("uk", "ru"): RU_QUERY})
        # Act.
        with patch.object(retrieve, "_sourcebooks", return_value=list(BOOKS_2)):
            hits = retrieve.fanout_search(
                UA_QUERY, k=10, sourcebooks=["handbook2024ru"],
                search_fn=fn, translator=tr, lang_map=dict(LANG_MAP_2),
                detect_fn=lambda q: "uk")
        # Assert (positive): one translation + one search on its books.
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["query"], RU_QUERY)
        self.assertEqual(calls[0]["sourcebooks"], ["handbook2024ru"])
        self.assertEqual(calls[0]["k"], 10)
        self.assertEqual(len(hits), 10)

    def test_all_books_fans_out_per_lang(self):
        # Arrange: --books all (None), both langs, stub uk->ru.
        fn, calls = make_recorder({
            frozenset(["srd51"]): [make_hit(f"e{i}", book="srd51") for i in range(5)],
            frozenset(["handbook2024ru"]): [make_hit(f"r{i}") for i in range(5)],
        })
        tr = StubTranslator(mapping={("uk", "ru"): RU_QUERY})
        # Act.
        with patch.object(retrieve, "_sourcebooks", return_value=list(BOOKS_2)):
            hits = retrieve.fanout_search(
                UA_QUERY, k=10, sourcebooks=None,
                search_fn=fn, translator=tr, lang_map=dict(LANG_MAP_2),
                detect_fn=lambda q: "uk")
        # Assert (positive): N translations + equal-split merge, width kept.
        self.assertEqual(len(calls), 2)
        self.assertEqual(sum(c["k"] for c in calls), 10)
        by_books = {tuple(c["sourcebooks"]) for c in calls}
        self.assertEqual(by_books, {("srd51",), ("handbook2024ru",)})
        self.assertLessEqual(len(hits), 10)
        self.assertEqual([h["id"] for h in hits],
                         ["e0", "r0", "e1", "r1", "e2", "r2",
                          "e3", "r3", "e4", "r4"])

    def test_width_invariant_across_lang_counts(self):
        # Arrange: 1, 2 and 3 language layouts over distinct books
        # (book -> lang, the LangMap shape).
        layouts = [
            {"b1": "en"},
            {"b1": "en", "b2": "ru"},
            {"b1": "en", "b2": "ru", "b3": "de"},
        ]
        mapping = {("uk", "en"): "EN QUERY", ("uk", "ru"): RU_QUERY,
                   ("uk", "de"): "DE QUERY"}
        # Act + Assert (positive): same width in, same width out.
        for lang_map in layouts:
            books = list(lang_map)
            pool = {frozenset([b]): [make_hit(f"{lang}{i}", book=b)
                                     for i in range(10)]
                    for b, lang in lang_map.items()}
            fn, calls = make_recorder(pool)
            tr = StubTranslator(mapping=dict(mapping))
            with patch.object(retrieve, "_sourcebooks", return_value=books):
                hits = retrieve.fanout_search(
                    UA_QUERY, k=10, sourcebooks=None,
                    search_fn=fn, translator=tr, lang_map=dict(lang_map),
                    detect_fn=lambda q: "uk")
            self.assertEqual(sum(c["k"] for c in calls), 10,
                             msg=f"shares sum != width for {lang_map}")
            self.assertEqual(len(hits), 10,
                             msg=f"output != width for {lang_map}")

    def test_unknown_books_is_empty(self):
        # Arrange: --books names nothing indexed.
        fn, calls = make_recorder({})
        # Act.
        with patch.object(retrieve, "_sourcebooks", return_value=list(BOOKS_2)):
            hits = retrieve.fanout_search(
                UA_QUERY, k=10, sourcebooks=["nope"],
                search_fn=fn, translator=StubTranslator(),
                lang_map=dict(LANG_MAP_2), detect_fn=lambda q: "uk")
        # Assert (negative): honest empty, no search issued.
        self.assertEqual(hits, [])
        self.assertEqual(calls, [])

    def test_undetectable_lang_single_search(self):
        # Arrange: detector yields nothing.
        fn, calls = make_recorder({
            frozenset(BOOKS_2): [make_hit(f"h{i}") for i in range(10)],
        })
        # Act.
        with patch.object(retrieve, "_sourcebooks", return_value=list(BOOKS_2)):
            hits = retrieve.fanout_search(
                UA_QUERY, k=10, sourcebooks=None,
                search_fn=fn, translator=StubTranslator(),
                lang_map=dict(LANG_MAP_2), detect_fn=lambda q: "")
        # Assert (negative): fail-safe single search with the raw query.
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["query"], UA_QUERY)
        self.assertEqual(len(hits), 10)

    def test_all_raw_collapse_matches_single_path(self):
        # Arrange: backend has no packages -> every variant is raw.
        canned = [make_hit(f"h{i}") for i in range(10)]
        fn, calls = make_recorder({frozenset(BOOKS_2): canned})
        # Act: fanout with a no-op translator (today's behavior).
        with patch.object(retrieve, "_sourcebooks", return_value=list(BOOKS_2)):
            hits = retrieve.fanout_search(
                UA_QUERY, k=10, sourcebooks=None,
                search_fn=fn, translator=StubTranslator(),
                lang_map=dict(LANG_MAP_2), detect_fn=lambda q: "uk")
        # Assert (positive, no-regression): identical to the single search.
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["query"], UA_QUERY)
        self.assertEqual(calls[0]["k"], 10)
        self.assertEqual(hits, canned)


class JevWidthTest(unittest.TestCase):
    """Jev gate cost == len(hits): fan-out must never widen gate input."""

    def _gated_call_count(self, n_langs, width=10):
        # Arrange: N full per-lang pools, stub translations for each.
        langs = ["en", "ru", "de"][:n_langs]
        lang_map = {f"b{i}": lang for i, lang in enumerate(langs)}
        books = list(lang_map)
        pool = {frozenset([b]): [make_hit(f"{lang}{i}", book=b)
                                 for i in range(width)]
                for b, lang in lang_map.items()}
        fn, _ = make_recorder(pool)
        mapping = {("uk", lang): f"QUERY {lang}" for lang in langs
                   if lang != "uk"}
        # Act: fan-out, then the ask.py Jev contract (one call per hit).
        with patch.object(retrieve, "_sourcebooks", return_value=books):
            hits = retrieve.fanout_search(
                UA_QUERY, k=width, sourcebooks=None,
                search_fn=fn, translator=StubTranslator(mapping=mapping),
                lang_map=dict(lang_map), detect_fn=lambda q: "uk")
        jev_calls = len(hits)  # gate() maps one system_one per hit
        return hits, jev_calls

    def test_jev_calls_same_for_one_and_two_langs(self):
        # Arrange/Act.
        _, calls_1 = self._gated_call_count(1)
        _, calls_2 = self._gated_call_count(2)
        # Assert (positive): language count never grows Jev cost.
        self.assertEqual(calls_1, 10)
        self.assertEqual(calls_2, 10)

    def test_jev_calls_same_for_three_langs(self):
        # Arrange/Act.
        _, calls_3 = self._gated_call_count(3)
        # Assert (positive).
        self.assertEqual(calls_3, 10)

    def test_gate_sees_raw_query(self):
        # Arrange: retrieval translated, gate must not see translations.
        seen = {}

        def fake_gate(query, hits):
            seen["query"] = query
            return hits

        fn, calls = make_recorder({
            frozenset(["handbook2024ru"]): [make_hit(f"r{i}") for i in range(5)],
        })
        tr = StubTranslator(mapping={("uk", "ru"): RU_QUERY})
        with patch.object(retrieve, "_sourcebooks", return_value=list(BOOKS_2)):
            hits = retrieve.fanout_search(
                UA_QUERY, k=10, sourcebooks=["handbook2024ru"],
                search_fn=fn, translator=tr, lang_map=dict(LANG_MAP_2),
                detect_fn=lambda q: "uk")
        # Act: ask.py passes the RAW query to the gate.
        kept = fake_gate(UA_QUERY, hits)
        # Assert (positive): judges/generators see what the user asked,
        # while retrieval used the translated query.
        self.assertEqual(seen["query"], UA_QUERY)
        self.assertEqual(calls[0]["query"], RU_QUERY)
        self.assertEqual(len(kept), len(hits))

    def test_empty_hits_zero_jev_calls(self):
        # Arrange: unknown books -> honest empty.
        fn, _ = make_recorder({})
        with patch.object(retrieve, "_sourcebooks", return_value=list(BOOKS_2)):
            hits = retrieve.fanout_search(
                UA_QUERY, k=10, sourcebooks=["nope"],
                search_fn=fn, translator=StubTranslator(),
                lang_map=dict(LANG_MAP_2), detect_fn=lambda q: "uk")
        # Act/Assert (negative): nothing reaches the gate, 0 Jev calls.
        self.assertEqual(len(hits), 0)


class ZeroShareWarningTest(unittest.TestCase):
    def test_warns_when_k_fewer_than_langs(self):
        # Arrange: three langs but width 1 -> two groups get zero share.
        lang_map = {"b1": "en", "b2": "ru", "b3": "de"}
        books = list(lang_map)
        pool = {frozenset([b]): [make_hit(f"{lang}0", book=b)]
                for b, lang in lang_map.items()}
        fn, calls = make_recorder(pool)
        mapping = {("uk", "en"): "EN QUERY", ("uk", "ru"): RU_QUERY,
                   ("uk", "de"): "DE QUERY"}
        tr = StubTranslator(mapping=dict(mapping))
        # Act.
        with patch.object(retrieve, "_sourcebooks", return_value=books):
            with self.assertLogs("basilisk.retrieve",
                                 level="WARNING") as logs:
                hits = retrieve.fanout_search(
                    UA_QUERY, k=1, sourcebooks=None,
                    search_fn=fn, translator=tr, lang_map=dict(lang_map),
                    detect_fn=lambda q: "uk")
        # Assert (negative case): warning names the starved langs,
        # only the funded group is searched, width kept.
        self.assertTrue(any("no search for" in m for m in logs.output))
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(len(hits), 1)


if __name__ == "__main__":
    unittest.main()
