"""CONTEXT budget in tokens (TZ C9.4, audit CORE-08).

A 12,000-char cap cut the CONTEXT mid-passage: list_all with k=15 lost a
passage tail and its page tag. Passages are now packed whole by rank into
the provider's budget; the rest is dropped whole and counted. Fakes only.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm
from basilisk.api import AskRequest, ExecutionContext, Ports, RagEngine
from basilisk.credentials import Credentials

LIBRARY = ExecutionContext.local()


def passage(i, chars=800):
    body = f"rule {i} " + "x" * chars
    return {"id": f"srd51-{i}", "text": body[:chars],
            "metadata": {"sourcebook": "srd51", "page": i + 1}}


K15 = [passage(i) for i in range(15)]


class Prompt(llm.LLMProvider):
    model = "fake"

    def __init__(self, budget):
        self.context_tokens = budget
        self.user = None

    def complete(self, system_prompt, user_prompt):
        self.user = user_prompt
        return "ok. Sources: [srd51, p.1]"


def context_block(user_prompt):
    return user_prompt.split("CONTEXT:\n", 1)[1].split("\n\nQUERY:", 1)[0]


class PackTest(unittest.TestCase):
    def test_list_all_k15_has_no_cut_passage(self):
        for name, budget in (("groq", llm.GroqProvider.context_tokens),
                             ("gemini", llm.GeminiProvider.context_tokens),
                             ("tight", 1000)):
            p = Prompt(budget)
            llm.answer("List all rules", K15, p, list_all=True, answer_lang="en")
            ctx = context_block(p.user)
            pieces = ctx.split("\n\n---\n\n")
            with self.subTest(provider=name):
                self.assertTrue(pieces)
                texts = {c["text"] for c in K15}
                for piece in pieces:
                    tag, text = piece.split("\n", 1)
                    self.assertRegex(tag, r"^\[srd51, p\.\d+\]$")
                    self.assertIn(text, texts)  # whole, never a prefix
                self.assertLessEqual(llm.estimate_tokens(ctx), budget)

    def test_generous_budget_keeps_all_fifteen(self):
        pack = llm.pack_context(K15, llm.GeminiProvider.context_tokens)
        self.assertEqual((len(pack.used), len(pack.dropped)), (15, 0))

    def test_rank_order_is_kept_and_a_smaller_passage_still_fits(self):
        big, small = passage(1, chars=3000), passage(2, chars=100)
        top = passage(0, chars=300)
        pack = llm.pack_context([top, big, small], budget_tokens=200)
        self.assertEqual([c["id"] for c in pack.used], ["srd51-0", "srd51-2"])
        self.assertEqual([c["id"] for c in pack.dropped], ["srd51-1"])

    def test_dropping_is_warned_once_with_counts_only(self):
        with self.assertLogs(llm.log, "WARNING") as logs:
            llm.answer("List all rules", K15, Prompt(1000), answer_lang="en")
        self.assertEqual(len(logs.output), 1)
        self.assertIn("12 passage(s) dropped whole", logs.output[0])
        self.assertNotIn("rule 3", "".join(logs.output))

    def test_no_budget_keeps_everything(self):
        self.assertEqual(len(llm.pack_context(K15, None).used), 15)
        self.assertIsNone(llm.context_budget(object()))

    def test_estimate_never_undercounts_cyrillic(self):
        self.assertEqual(llm.estimate_tokens(""), 0)
        self.assertEqual(llm.estimate_tokens("абв"), 1)
        self.assertEqual(llm.estimate_tokens("абвг"), 2)


class AskReportsContextUseTest(unittest.TestCase):
    def test_counts_match_the_prompt(self):
        eng = RagEngine(ports=Ports(fanout_fn=lambda q, **kw: list(K15),
                                    query_lang_detect_fn=lambda q: "en"))
        p = Prompt(1000)
        res = eng.ask(AskRequest(query="List all rules", use_intent=False),
                      Credentials(), provider=p, context=LIBRARY)
        shown = context_block(p.user).count("[srd51, p.")
        d = res.diagnostics
        self.assertEqual(d.used_hits, shown)
        self.assertEqual(d.used_hits + d.dropped_hits, 15)
        self.assertGreater(d.dropped_hits, 0)

    def test_stream_done_reports_the_same(self):
        eng = RagEngine(ports=Ports(fanout_fn=lambda q, **kw: list(K15),
                                    query_lang_detect_fn=lambda q: "en"))
        events = list(eng.ask_stream(AskRequest(query="q", use_intent=False),
                                     Credentials(), provider=Prompt(1000), context=LIBRARY))
        d = events[-1].result.diagnostics
        self.assertEqual(d.used_hits + d.dropped_hits, 15)


if __name__ == "__main__":
    unittest.main()


class WindowPrompt(llm.LLMProvider):
    model = "fake"
    context_tokens = 4_000
    model_window_tokens = 500
    completion_reserve_tokens = 100

    def __init__(self):
        self.system = self.user = None

    def complete(self, system_prompt, user_prompt):
        self.system, self.user = system_prompt, user_prompt
        return "ok. Sources: [srd51, p.1]"


class PromptWindowTest(unittest.TestCase):
    def test_history_and_context_fit_the_model_window(self):
        history = tuple(
            llm.Turn("user" if i % 2 == 0 else "assistant",
                     f"turn {i} " + "y" * 900)
            for i in range(6))
        p = WindowPrompt()
        llm.answer("the question", K15, p, history=history, answer_lang="en")
        self.assertLessEqual(
            llm.estimate_tokens(p.system + p.user), 400)
        self.assertIn("the question", p.user)
        self.assertNotIn("turn 0", p.user)  # oldest turns dropped first

    def test_the_answer_prompt_keeps_the_raw_question(self):
        p = WindowPrompt()
        llm.answer("raw question", K15, p, history=(
            llm.Turn("user", "earlier"),), answer_lang="en")
        self.assertIn("QUERY: raw question", p.user)

    def test_a_generous_window_keeps_the_history(self):
        p = WindowPrompt()
        p.model_window_tokens = 100_000
        llm.answer("q", K15, p, history=(
            llm.Turn("user", "earlier"),), answer_lang="en")
        self.assertIn("earlier", p.user)
