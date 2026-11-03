"""Answer harness L1 (TZ C11.7): pure parts of evals/answers.py.

Cache keys tie an answer to its exact prompt and model; judge() checks
citations, refusals, language and needles; summarize() applies the §1.4
thresholds and never reports PASS on no data. No LLM, no index.
"""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("eval_answers", ROOT / "evals" / "answers.py")
answers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(answers)

USED = [{"id": "c0", "text": "Grappling...", "metadata": {"sourcebook": "srd51", "page": 74}}]
ANSWER = {"type": "procedural", "lang": "en", "expected_behavior": "answer"}
NEGATIVE = {"type": "negative", "lang": "en", "expected_behavior": "abstain"}


class CacheKeyTest(unittest.TestCase):
    def test_prompt_or_model_change_misses(self):
        k = answers.cache_key("S", "U", "m1")
        self.assertEqual(k, answers.cache_key("S", "U", "m1"))
        self.assertNotEqual(k, answers.cache_key("S", "U", "m2"))
        self.assertNotEqual(k, answers.cache_key("S", "U2", "m1"))

    def test_refusal_key_follows_wording_context_and_language(self):
        entry = {"lang": "uk"}
        used = [{"id": "c0", "text": "Grappling"}]
        self.assertEqual(answers.refusal_key(entry, used, "Not found"),
                         answers.refusal_key(entry, list(used), "Not found"))
        self.assertNotEqual(answers.refusal_key(entry, used, "Not found"),
                            answers.refusal_key(entry, used, "Не знайдено"))
        self.assertNotEqual(answers.refusal_key(entry, used, "Not found"),
                            answers.refusal_key(entry, [{"id": "c0",
                                                         "text": "Other"}],
                                                "Not found"))
        self.assertNotEqual(answers.refusal_key(entry, used, "Not found"),
                            answers.refusal_key({"lang": "en"}, used,
                                                "Not found"))
        # Production abstains pass an empty context; the wording still counts.
        self.assertNotEqual(answers.refusal_key(entry, [], "Not found"),
                            answers.refusal_key(entry, [], "Не знайдено"))


class BaselineTest(unittest.TestCase):
    def test_missing_baseline_is_empty_not_a_pass(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            data = answers.load_baseline(Path(tmp) / "missing.json")
        self.assertEqual(data["entries"], {})

    def test_roundtrip_and_prompt_set_identity(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            data = {"version": 1, "run": {"model": "m"},
                    "entries": {"g001": {"prompt_sha256": "k", "answer": "A"}}}
            answers.save_baseline(path, data)
            loaded = answers.load_baseline(path)
            self.assertEqual(loaded, data)
            changed = {"g001": {"prompt_sha256": "k2", "answer": "A"}}
            self.assertNotEqual(answers.prompt_set_hash(data["entries"]),
                                answers.prompt_set_hash(changed))

    def test_corpus_identity_is_fail_closed(self):
        recorded = {"books": ["srd51.jsonl"], "model": "m", "count": 3,
                    "content_hash": "h1"}
        current = {"books": ["srd51.jsonl"], "model": "m", "count": 3,
                   "content_hash": "h1"}
        self.assertTrue(answers.corpus_matches(recorded, current))
        self.assertFalse(answers.corpus_matches(
            recorded, {**current, "count": 4}))
        self.assertFalse(answers.corpus_matches({}, current))
        self.assertFalse(answers.corpus_matches(
            recorded, {**current, "content_hash": "h2"}))
        self.assertFalse(answers.corpus_matches(
            recorded, {k: v for k, v in current.items()
                       if k != "content_hash"}))
        self.assertFalse(answers.corpus_matches(
            {k: v for k, v in recorded.items() if k != "content_hash"},
            current))

    def test_unsupported_version_is_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            path.write_text('{"version": 99, "entries": {}}')
            with self.assertRaises(ValueError):
                answers.load_baseline(path)

    def test_committed_baseline_covers_every_answer_entry(self):
        import json
        data = answers.load_baseline(answers.BASELINE)
        dataset = json.loads(answers.DATASET.read_text(encoding="utf-8"))
        expected = {e["id"] for e in dataset
                    if e.get("type") not in answers.SKIP_TYPES}
        self.assertEqual(set(data["entries"]), expected)
        self.assertEqual(data["run"]["temperature"], 0.0)
        self.assertIsNone(data["run"]["seed"])
        self.assertGreater(data["run"]["corpus"]["count"], 0)


class ReplayTest(unittest.TestCase):
    class Provider:
        model = "m"
        context_tokens = 100

    ENTRY = {"id": "g1", "query": "q", "system": "dnd-5e",
             "type": "factual", "lang": "en"}
    ROW = {"id": "c1", "text": "evidence", "metadata": {}}

    def test_uncached_missing_chunk_and_key_mismatch(self):
        self.assertEqual(answers.replay_entry(
            self.ENTRY, None, {}, None, self.Provider)[0], "uncached")
        item = {"prompt_sha256": "k", "answer": "A", "used_ids": ["missing"],
                "source": "provider"}
        self.assertEqual(answers.replay_entry(
            self.ENTRY, item, {}, None, self.Provider)[0], "stale")
        with patch("basilisk.llm.build_answer_prompts",
                   return_value=("S", "U")):
            item = {"prompt_sha256": "wrong", "answer": "A", "used_ids": ["c1"],
                    "source": "provider"}
            self.assertEqual(answers.replay_entry(
                self.ENTRY, item, {"c1": self.ROW}, None,
                self.Provider)[0], "stale")
            item = {"prompt_sha256": answers.cache_key("S", "U", "m"),
                    "answer": "A", "used_ids": ["c1"],
                    "source": "provider"}
            self.assertEqual(answers.replay_entry(
                self.ENTRY, item, {"c1": self.ROW}, None, self.Provider),
                ("recorded", "A", [self.ROW]))

    def test_local_refusal_uses_current_wording(self):
        entry = {"id": "g1", "query": "q", "lang": "en",
                 "type": "negative", "expected_behavior": "abstain"}
        with patch("basilisk.llm.refusal", return_value="Not found"):
            item = {"prompt_sha256": answers.refusal_key(entry, [], "Not found"),
                    "answer": "Not found", "used_ids": [],
                    "source": "local-refusal"}
            self.assertEqual(answers.replay_entry(
                entry, item, {}, None, self.Provider)[0], "recorded")
            old = {"prompt_sha256": answers.refusal_key(entry, [], "Old wording"),
                   "answer": "Old wording", "used_ids": [],
                   "source": "local-refusal"}
            self.assertEqual(answers.replay_entry(
                entry, old, {}, None, self.Provider)[0], "stale")


class JudgeTest(unittest.TestCase):
    def test_cited_answer(self):
        c = answers.judge(ANSWER, "You grapple with Athletics. Sources: [srd51, p.74]", USED)
        self.assertEqual((c["citations_ok"], c["refusal_ok"], c["lang_ok"]), (True, None, True))

    def test_uncited_or_invented_citation_fails(self):
        self.assertFalse(answers.judge(ANSWER, "You grapple with Athletics.", USED)["citations_ok"])
        bad = answers.judge(ANSWER, "Athletics [srd51, p.74] and [srd51, p.999].", USED)
        self.assertEqual((bad["citations_ok"], bad["invalid"]), (False, ["[srd51, p.999]"]))

    def test_negative_must_refuse_and_not_invent(self):
        ok = answers.judge(NEGATIVE, "Not found in [srd51].", USED)
        self.assertEqual((ok["refusal_ok"], ok["citations_ok"],
                          ok["refusal_no_invented_citation"]), (True, None, True))
        bad = answers.judge(NEGATIVE, "Not found [srd51, p.999].", USED)
        self.assertFalse(bad["refusal_no_invented_citation"])
        self.assertFalse(answers.judge(
            NEGATIVE, "The Blood Hunter hunts.", USED)["refusal_ok"])

    def test_unexpected_refusal_is_not_a_citation_pass(self):
        c = answers.judge(ANSWER, "Not found in [srd51].", USED)
        self.assertTrue(c["unexpected_refusal"])
        self.assertIsNone(c["citations_ok"])

    def test_wrong_language(self):
        uk = dict(ANSWER, lang="uk")
        self.assertFalse(answers.judge(uk, "You grapple with Athletics. [srd51, p.74]",
                                       USED)["lang_ok"])

    def test_answer_and_correction_needles(self):
        e = dict(ANSWER, answer_needles=["athletics"], correction_needles=["8 hours", "1 hour"])
        c = answers.judge(e, "Athletics check; a short rest is 1 hour [srd51, p.74]", USED)
        self.assertEqual((c["needles_ok"], c["correction_ok"]), (True, True))


class SummaryTest(unittest.TestCase):
    def row(self, cite, refusal=None):
        return {"checks": {"citations_ok": cite, "refusal_ok": refusal, "lang_ok": True}}

    def test_thresholds(self):
        good = [self.row(True)] * 19 + [self.row(False)] + [self.row(True, True)]
        self.assertTrue(answers.summarize(good)["pass"])  # 20/21 >= 0.95
        bad_refusal = [self.row(True), self.row(True, False)]
        self.assertFalse(answers.summarize(bad_refusal)["pass"])
        low_cite = [self.row(True)] * 9 + [self.row(False)]
        self.assertFalse(answers.summarize(low_cite)["pass"])

    def test_no_cached_answers_is_not_a_pass(self):
        s = answers.summarize([{"status": "uncached"}])
        self.assertEqual((s["cached"], s["uncached"]), (0, 1))
        self.assertTrue(answers.verdict(s).startswith("NO CACHED ANSWERS"))

    def test_stale_or_missing_entry_blocks_pass(self):
        rows = [self.row(True), {"status": "stale"}, {"status": "uncached"}]
        s = answers.summarize(rows)
        self.assertFalse(s["complete"])
        self.assertFalse(s["pass"])
        self.assertTrue(answers.verdict(s).startswith("INCOMPLETE BASELINE"))

    def test_unexpected_refusal_or_invented_refusal_citation_fails(self):
        rows = [self.row(True), {"checks": {
            "citations_ok": True, "refusal_ok": None,
            "unexpected_refusal": True}}]
        self.assertFalse(answers.summarize(rows)["pass"])
        rows = [self.row(True), {"checks": {
            "citations_ok": None, "refusal_ok": True,
            "refusal_no_invented_citation": False}}]
        self.assertFalse(answers.summarize(rows)["pass"])

    def test_empty_result_set_never_passes(self):
        s = answers.summarize([])
        self.assertFalse(s["complete"])
        self.assertFalse(s["pass"])
        self.assertTrue(answers.verdict(s).startswith("NO CACHED ANSWERS"))


if __name__ == "__main__":
    unittest.main()
