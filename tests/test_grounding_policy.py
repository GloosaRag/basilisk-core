"""Grounding policy LOOSE / STANDARD (TZ C9.6, audit CORE-09).

STANDARD and STRICT domains get stricter answer rules and answer an empty
CONTEXT with a fixed "not found" — without calling (or paying) the
provider — plus a machine signal `abstained`. LOOSE (D&D) is unchanged:
same prompt, the model still decides. Fakes only.
"""

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm
from basilisk.api import AskRequest, ExecutionContext, Ports, RagEngine
from basilisk.credentials import Credentials
from basilisk.domain import GroundingPolicy, get_adapter, register, unregister
from toy_domain import TOY

LIBRARY = ExecutionContext.local()

CTX = [{"id": "t-1", "text": "The limit is 5 users.",
        "metadata": {"sourcebook": "toy", "page": 3}}]


class Counting(llm.LLMProvider):
    model = "counting"

    def __init__(self):
        self.calls = 0

    def complete(self, system_prompt, user_prompt):
        self.calls += 1
        return "From the manual. Sources: [toy, p.3]"


class PromptTest(unittest.TestCase):
    def test_loose_dnd_prompt_is_unchanged_and_standard_is_stricter(self):
        dnd = llm.build_system_prompt(get_adapter("dnd-5e"))
        self.assertIn('say "Not found in [sourcebook]"', dnd)
        standard = llm.build_system_prompt(TOY)  # TOY is STANDARD
        self.assertIn("never add facts from outside it", standard)
        self.assertIn('reply only with "Not found"', standard)
        self.assertNotIn("[sourcebook]", standard)
        self.assertTrue(standard.startswith(TOY.answer_role + "\n"))

    def test_policy_changes_the_prompt_version(self):
        loose = dataclasses.replace(TOY, grounding=GroundingPolicy.LOOSE)
        self.assertNotEqual(llm.prompt_version(loose), llm.prompt_version(TOY))


class AbstainTest(unittest.TestCase):
    def test_standard_empty_context_refuses_without_the_provider(self):
        p = Counting()
        out = llm.answer("Яка межа користувачів?", [], p, adapter=TOY,
                         answer_lang="uk")
        self.assertEqual((out, p.calls), (llm.NOT_FOUND["uk"], 0))
        streamed = list(llm.answer_stream("q", [], p, adapter=TOY, answer_lang="ru"))
        self.assertEqual((streamed, p.calls), ([llm.NOT_FOUND["ru"]], 0))

    def test_standard_with_passages_asks_the_model(self):
        p = Counting()
        llm.answer("q", CTX, p, adapter=TOY, answer_lang="en")
        self.assertEqual(p.calls, 1)

    def test_loose_empty_context_still_asks_the_model(self):
        p = Counting()
        llm.answer("q", [], p, adapter=get_adapter("dnd-5e"), answer_lang="en")
        self.assertEqual(p.calls, 1)

    def test_unknown_language_refuses_in_english(self):
        self.assertEqual(llm.refusal("xx"), llm.NOT_FOUND["en"])
        self.assertEqual(llm.refusal(None), llm.NOT_FOUND["en"])


class ApiSignalTest(unittest.TestCase):
    def setUp(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)

    def engine(self, hits, **ports):
        return RagEngine(ports=Ports(fanout_fn=lambda q, **kw: list(hits),
                                     query_lang_detect_fn=lambda q: "uk", **ports))

    def ask(self, hits, **req):
        p = Counting()
        res = self.engine(hits).ask(AskRequest(query="Яка межа?", domain=TOY.id,
                                               use_intent=False, **req),
                                    Credentials(), provider=p, context=LIBRARY)
        return res, p

    def test_abstained_signal_and_no_provider_call(self):
        res, p = self.ask([])
        self.assertTrue(res.abstained)
        self.assertEqual((res.answer, p.calls), (llm.NOT_FOUND["uk"], 0))
        self.assertIsNone(res.diagnostics.usage)

    def test_answers_are_not_marked_abstained(self):
        res, p = self.ask(CTX)
        self.assertFalse(res.abstained)
        self.assertEqual(p.calls, 1)

    def test_stream_done_carries_the_signal(self):
        events = list(self.engine([]).ask_stream(
            AskRequest(query="q", domain=TOY.id, use_intent=False),
            Credentials(), provider=Counting(), context=LIBRARY))
        self.assertTrue(events[-1].result.abstained)
        self.assertEqual(events[-1].result.answer, llm.NOT_FOUND["uk"])

    def test_strict_judge_down_fails_closed_into_a_refusal(self):
        unregister(TOY.id)
        register(dataclasses.replace(TOY, grounding=GroundingPolicy.STRICT))

        def down(q, hits):
            raise TimeoutError("jev down")

        p = Counting()
        res = self.engine(CTX, gate_fn=down).ask(
            AskRequest(query="q", domain=TOY.id, use_intent=False, use_gate=True),
            Credentials(), provider=p, context=LIBRARY)
        self.assertEqual((res.gate_status, res.abstained, p.calls), ("failed", True, 0))


if __name__ == "__main__":
    unittest.main()
