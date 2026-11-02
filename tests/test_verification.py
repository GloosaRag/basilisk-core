"""Claim support verifier (P03.M02.S01.T01).

Citation validity is only membership: the page the model wrote resolves
to a carried chunk. Support is separate: the verifier must return an
exact quote from that chunk, and page/locator fields come from the index
row, never from the model. Fakes only.
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import citations, llm
from basilisk.api import AskRequest, ExecutionContext, Ports, RagEngine
from basilisk.credentials import Credentials
from basilisk.domain import GroundingPolicy, register, unregister
from basilisk.verification import (
    ClaimVerdict,
    VerificationResult,
    find_quote,
    segments,
    verify,
)
from toy_domain import TOY

LIBRARY = ExecutionContext.local()

CTX = [{
    "id": "c0",
    "text": "The limit is 5 users.",
    "metadata": {"sourcebook": "toy", "page": 3, "page_label": "3"},
}]


class Answerer(llm.LLMProvider):
    model = "answerer"

    def complete(self, system_prompt, user_prompt):
        return "The limit is 5 users. Sources: [toy, p.3]"


class Verifier(llm.LLMProvider):
    model = "verifier"

    def __init__(self, payload):
        self.payload = payload
        self.calls = 0
        self.prompts = []

    def complete(self, system_prompt, user_prompt):
        self.calls += 1
        self.prompts.append((system_prompt, user_prompt))
        return self.payload


def verdict(segment_id, status, evidence=(), reason=None):
    return json.dumps({"claims": [{
        "segment_id": segment_id,
        "status": status,
        "evidence": list(evidence),
        "reason": reason,
    }]})


class SegmentTest(unittest.TestCase):
    def test_sentences_and_markdown_lines_become_claims(self):
        answer = "The limit is 5 users. Ask the owner.\nSources: [toy, p.3]"
        found = segments(answer)
        self.assertEqual([s.text for s in found],
                         ["The limit is 5 users.", "Ask the owner."])
        self.assertEqual(answer[found[0].start:found[0].end],
                         "The limit is 5 users.")

    def test_standalone_marker_is_not_a_claim(self):
        self.assertEqual(segments("[toy, p.3]"), [])

    def test_sources_on_the_same_line_is_not_a_claim(self):
        self.assertEqual([s.text for s in segments(
            "The limit is 5. Sources: [toy, p.3]")], ["The limit is 5."])

    def test_quote_matching_ignores_whitespace_only(self):
        self.assertEqual(find_quote("one  two\nthree", "two three"), (5, 14))


class SupportTest(unittest.TestCase):
    def test_valid_citation_and_wrong_claim_are_judged_separately(self):
        answer = "The limit is 500 users [toy, p.3]."
        found, invalid = citations.resolve(answer, CTX)
        self.assertEqual(len(found), 1)  # the locator is valid
        self.assertEqual(invalid, [])
        result = verify(
            answer, CTX,
            Verifier(verdict(0, "contradicted", [{
                "chunk_id": "c0", "quote": "The limit is 5 users."}])),
            mode=GroundingPolicy.STANDARD)
        self.assertEqual(result.status, "refused")
        self.assertEqual(result.claims[0].status, "contradicted")
        self.assertEqual(len(result.claims[0].evidence), 1)

    def test_existing_chunk_is_not_support_without_an_exact_quote(self):
        result = verify(
            "The limit is 500 users [toy, p.3].", CTX,
            Verifier(verdict(0, "supported", [{
                "chunk_id": "c0", "quote": "The limit is 500 users."}])),
            mode=GroundingPolicy.STANDARD)
        self.assertEqual(result.claims[0].status, "insufficient")
        self.assertEqual(result.claims[0].evidence, [])

    def test_unknown_chunk_and_invented_page_never_become_evidence(self):
        result = verify(
            "The limit is 5 users [toy, p.3].", CTX,
            Verifier(verdict(0, "supported", [
                {"chunk_id": "ghost", "quote": "The limit is 5 users."},
                {"chunk_id": "c0", "quote": "The limit is 5 users.",
                 "page_label": "999"},
            ])),
            mode=GroundingPolicy.STANDARD)
        self.assertEqual(result.status, "verified")
        self.assertEqual(len(result.claims[0].evidence), 1)
        span = result.claims[0].evidence[0]
        self.assertEqual((span.chunk_id, span.page_label), ("c0", "3"))
        self.assertEqual(span.quote, "The limit is 5 users.")

    def test_supported_without_any_evidence_is_insufficient(self):
        result = verify("The limit is 5 users.", CTX,
                        Verifier(verdict(0, "supported")),
                        mode=GroundingPolicy.STANDARD)
        self.assertEqual(result.claims[0].status, "insufficient")

    def test_contradiction_also_needs_a_span(self):
        result = verify("The limit is 500 users.", CTX,
                        Verifier(verdict(0, "contradicted")),
                        mode=GroundingPolicy.STANDARD)
        self.assertEqual(result.claims[0].status, "insufficient")

    def test_missing_verdict_does_not_silently_pass(self):
        result = verify("One claim. Another claim.", CTX,
                        Verifier(verdict(0, "supported", [{
                            "chunk_id": "c0", "quote": "The limit is 5 users."}])),
                        mode=GroundingPolicy.STANDARD)
        self.assertEqual([c.status for c in result.claims],
                         ["supported", "insufficient"])

    def test_no_numeric_score_is_exposed(self):
        self.assertNotIn("score", ClaimVerdict.model_fields)
        self.assertNotIn("score", VerificationResult.model_fields)


class FailureTest(unittest.TestCase):
    def test_malformed_output_is_unavailable_not_a_pass(self):
        result = verify("A claim.", CTX, Verifier("not json"),
                        mode=GroundingPolicy.STANDARD)
        self.assertEqual(result.status, "unavailable")

    def test_provider_failure_is_unavailable(self):
        class Down(Verifier):
            def complete(self, system_prompt, user_prompt):
                raise TimeoutError("down")

        result = verify("A claim.", CTX, Down(""),
                        mode=GroundingPolicy.STANDARD)
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.reason, "TimeoutError")

    def test_refusal_is_not_a_claim_set(self):
        class NeverCalled(Verifier):
            def complete(self, system_prompt, user_prompt):
                raise AssertionError("must not be called")

        result = verify("Not found in [toy].", CTX, NeverCalled(""),
                        mode=GroundingPolicy.STRICT)
        self.assertEqual((result.status, result.claims), ("refused", []))

    def test_loose_mode_does_not_call_the_verifier(self):
        class NeverCalled(Verifier):
            def complete(self, system_prompt, user_prompt):
                raise AssertionError("must not be called")

        result = verify("A claim.", CTX, NeverCalled(""),
                        mode=GroundingPolicy.LOOSE)
        self.assertEqual(result.status, "not_run")


class EngineTest(unittest.TestCase):
    def setUp(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)

    def engine(self, hits=CTX):
        return RagEngine(ports=Ports(
            fanout_fn=lambda query, **kw: list(hits),
            query_lang_detect_fn=lambda query: "en"))

    def request(self):
        return AskRequest(query="What is the limit?", domain=TOY.id,
                          use_intent=False, mode="standard")

    def test_standard_answer_carries_support(self):
        checker = Verifier(verdict(0, "supported", [{
            "chunk_id": "c0", "quote": "The limit is 5 users."}]))
        result = self.engine().ask(
            self.request(), Credentials(), provider=Answerer(),
            verifier=checker, context=LIBRARY)
        self.assertEqual(result.verification.status, "verified")
        self.assertEqual(checker.calls, 1)
        self.assertIn("CLAIMS:", checker.prompts[0][1])

    def test_stream_done_carries_support(self):
        checker = Verifier(verdict(0, "supported", [{
            "chunk_id": "c0", "quote": "The limit is 5 users."}]))
        events = list(self.engine().ask_stream(
            self.request(), Credentials(), provider=Answerer(),
            verifier=checker, context=LIBRARY))
        self.assertEqual(events[-1].result.verification.status, "verified")

    def test_loose_domain_skips_the_verifier(self):
        class NeverCalled(Verifier):
            def complete(self, system_prompt, user_prompt):
                raise AssertionError("must not be called")

        result = self.engine().ask(
            AskRequest(query="What is the limit?", domain="dnd-5e",
                       use_intent=False),
            Credentials(), provider=Answerer(), verifier=NeverCalled(""),
            context=LIBRARY)
        self.assertIsNone(result.verification)


class PassagesTest(unittest.TestCase):
    def test_page_and_locator_come_from_the_chunk_metadata(self):
        passages = [{
            "id": "c9",
            "text": "Line one.\nLine two.",
            "metadata": {"sourcebook": "doc", "page": 7, "page_label": "vii",
                         "locator": "p.vii"},
        }]
        result = verify(
            "Line two.", passages,
            Verifier(verdict(0, "supported", [{
                "chunk_id": "c9", "quote": "Line two."}])),
            mode=GroundingPolicy.STANDARD)
        span = result.claims[0].evidence[0]
        self.assertEqual((span.page_label, span.locator), ("vii", "p.vii"))
        self.assertEqual((span.start, span.end), (10, 19))


if __name__ == "__main__":
    unittest.main()
