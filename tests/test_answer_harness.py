"""Answer harness L1 (TZ C11.7): pure parts of evals/answers.py.

Cache keys tie an answer to its exact prompt and model; judge() checks
citations, refusals, language and needles; summarize() applies the §1.4
thresholds and never reports PASS on no data. No LLM, no index.
"""

import importlib.util
import unittest
from pathlib import Path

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
        self.assertNotEqual(k, answers.cache_key("S", "U2", "m1"))
        self.assertNotEqual(k, answers.cache_key("S", "U", "m2"))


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
        self.assertEqual((ok["refusal_ok"], ok["citations_ok"]), (True, True))
        self.assertFalse(answers.judge(NEGATIVE, "The Blood Hunter hunts.", USED)["refusal_ok"])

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


if __name__ == "__main__":
    unittest.main()
