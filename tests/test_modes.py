"""Grounding modes STANDARD / STRICT (P03.M02.S01.T02).

A request may strengthen the domain's mode, never weaken it. An explicit
mode runs the claim verifier: STANDARD degrades safely when it is down,
STRICT refuses instead of silently falling back to LOOSE and publishes
only supported segments. Fakes only.
"""

import dataclasses
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import llm
from basilisk.api import AskRequest, ExecutionContext, Ports, RagEngine
from basilisk.credentials import Credentials
from basilisk.domain import GroundingPolicy, register, unregister
from toy_domain import TOY

LIBRARY = ExecutionContext.local()
STRICT = dataclasses.replace(TOY, id="toy-strict",
                             grounding=GroundingPolicy.STRICT)

CTX = [{
    "id": "c0",
    "text": "The limit is 5 users.",
    "metadata": {"sourcebook": "toy", "page": 3, "page_label": "3"},
}]

ANSWER = ("The limit is 5 users [toy, p.3]. "
          "The limit is 500 users.")


def claims(*verdicts):
    return json.dumps({"claims": list(verdicts)})


def supported(segment: int, quote: str) -> dict:
    return {"segment_id": segment, "status": "supported",
            "evidence": [{"chunk_id": "c0", "quote": quote}]}


def contradicted(segment: int, quote: str) -> dict:
    return {"segment_id": segment, "status": "contradicted",
            "evidence": [{"chunk_id": "c0", "quote": quote}]}


class Answerer(llm.LLMProvider):
    model = "answerer"

    def __init__(self, text: str = ANSWER):
        self.text = text

    def complete(self, system_prompt, user_prompt):
        return self.text


class Verifier(llm.LLMProvider):
    model = "verifier"

    def __init__(self, payload: str):
        self.payload = payload
        self.calls = 0

    def complete(self, system_prompt, user_prompt):
        self.calls += 1
        return self.payload


class Down(Verifier):
    def complete(self, system_prompt, user_prompt):
        self.calls += 1
        raise TimeoutError("verifier down")


class ModeTest(unittest.TestCase):
    def setUp(self):
        register(TOY)
        register(STRICT)
        self.addCleanup(unregister, STRICT.id)
        self.addCleanup(unregister, TOY.id)

    def engine(self, hits=CTX):
        return RagEngine(ports=Ports(
            fanout_fn=lambda query, **kw: list(hits),
            query_lang_detect_fn=lambda query: "en"))

    def ask(self, mode, verifier, domain=TOY.id, answer=ANSWER):
        return self.engine().ask(
            AskRequest(query="What is the limit?", domain=domain,
                       use_intent=False, mode=mode),
            Credentials(), provider=Answerer(answer), verifier=verifier,
            context=LIBRARY)

    def test_domain_mode_cannot_be_weakened(self):
        result = self.ask("loose", Verifier(claims(
            supported(0, "The limit is 5 users."),
            contradicted(1, "The limit is 5 users."))),
            domain=STRICT.id)
        self.assertEqual(result.mode, "strict")
        self.assertIsNotNone(result.verification)
        self.assertEqual(result.answer, "The limit is 5 users [toy, p.3].")

    def test_request_can_strengthen_a_loose_domain(self):
        result = self.ask("strict", Verifier(claims(
            supported(0, "The limit is 5 users."),
            supported(1, "The limit is 5 users."))),
            domain="dnd-5e")
        self.assertEqual(result.mode, "strict")
        self.assertIsNotNone(result.verification)

    def test_standard_degrades_when_the_verifier_is_down(self):
        result = self.ask("standard", Down(""))
        self.assertEqual(result.answer, ANSWER)
        self.assertEqual(result.verification.status, "unavailable")
        self.assertIn("verification", result.diagnostics.degraded)

    def test_strict_refuses_when_the_verifier_is_down(self):
        result = self.ask("strict", Down(""), domain=STRICT.id)
        self.assertEqual(result.answer, llm.NOT_FOUND["en"])
        self.assertTrue(result.abstained)
        self.assertEqual(result.verification.status, "unavailable")

    def test_strict_publishes_only_supported_segments(self):
        result = self.ask("strict", Verifier(claims(
            supported(0, "The limit is 5 users."),
            contradicted(1, "The limit is 5 users."))),
            domain=STRICT.id)
        self.assertEqual(result.answer, "The limit is 5 users [toy, p.3].")
        self.assertEqual(result.verification.invalidated_claims,
                         ["The limit is 500 users."])
        self.assertEqual(len(result.citations), 1)

    def test_standard_without_a_valid_citation_refuses(self):
        result = self.ask(
            "standard", Verifier(claims(supported(0, "The limit is 5 users."))),
            answer="The limit is 5 users.")
        self.assertEqual(result.answer, llm.NOT_FOUND["en"])
        self.assertTrue(result.abstained)

    def test_mode_is_reflected_in_stream_meta_and_done(self):
        checker = Verifier(claims(
            supported(0, "The limit is 5 users."),
            contradicted(1, "The limit is 5 users.")))
        events = list(self.engine().ask_stream(
            AskRequest(query="What is the limit?", domain=STRICT.id,
                       use_intent=False, mode="strict"),
            Credentials(), provider=Answerer(), verifier=checker,
            context=LIBRARY))
        self.assertEqual(events[0].mode, "strict")
        self.assertEqual(events[-1].result.mode, "strict")
        self.assertEqual([event.type for event in events],
                         ["meta", "status", "verified_segment", "done"])
        self.assertEqual(events[1].phase, "verifying")
        self.assertEqual(events[2].text, "The limit is 5 users [toy, p.3].")
        self.assertEqual(events[-1].result.answer,
                         "The limit is 5 users [toy, p.3].")

    def test_standard_marks_tokens_provisional(self):
        checker = Verifier(claims(supported(0, "The limit is 5 users.")))
        events = list(self.engine().ask_stream(
            AskRequest(query="What is the limit?", domain=TOY.id,
                       use_intent=False, mode="standard"),
            Credentials(), provider=Answerer("The limit is 5 users [toy, p.3]."),
            verifier=checker, context=LIBRARY))
        kinds = [event.type for event in events]
        self.assertEqual(kinds[0], "meta")
        self.assertEqual(events[1].type, "status")
        self.assertEqual(events[1].phase, "provisional")
        self.assertIn("token", kinds)
        self.assertEqual(events[-2].type, "status")
        self.assertEqual(events[-2].phase, "verifying")
        self.assertEqual(events[-1].type, "done")

    def test_strict_down_stream_refuses_without_verified_segment(self):
        events = list(self.engine().ask_stream(
            AskRequest(query="What is the limit?", domain=STRICT.id,
                       use_intent=False, mode="strict"),
            Credentials(), provider=Answerer(), verifier=Down(""),
            context=LIBRARY))
        self.assertEqual([event.type for event in events],
                         ["meta", "status", "done"])
        self.assertEqual(events[-1].result.answer, llm.NOT_FOUND["en"])

    def test_no_explicit_mode_keeps_the_legacy_path(self):
        checker = Verifier(claims(supported(0, "The limit is 5 users.")))
        result = self.engine().ask(
            AskRequest(query="What is the limit?", domain=TOY.id,
                       use_intent=False),
            Credentials(), provider=Answerer(), verifier=checker,
            context=LIBRARY)
        self.assertEqual(result.mode, "standard")
        self.assertIsNone(result.verification)
        self.assertEqual(checker.calls, 0)


if __name__ == "__main__":
    unittest.main()
