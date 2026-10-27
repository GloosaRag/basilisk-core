"""Follow-up questions in a conversation (TZ A7.4).

The rewrite feeds retrieval only; intent, the gate and the answer prompt
keep the raw question; without history every prompt is unchanged byte
for byte. Fakes only: no index, no model, no network.
"""

import unittest

from pydantic import ValidationError

from basilisk import followup
from basilisk.api import AskRequest, ExecutionContext, HistoryTurn, Ports, RagEngine
from basilisk.credentials import Credentials
from basilisk.followup import Turn
from basilisk.llm import build_answer_prompts

LIBRARY = ExecutionContext.local()

HIT = {"id": "srd51-p74-0", "text": "Grappling uses Athletics.", "score": 0.9,
       "metadata": {"sourcebook": "srd51", "page": 74, "page_type": "Content",
                    "lang": "en"}}
HISTORY = [HistoryTurn(role="user", text="How does grappling work?"),
           HistoryTurn(role="assistant", text="Use Athletics. Sources: [srd51, p.74]")]


class Provider:
    """Duck-typed provider: the first call may be the rewrite."""

    model = "fake"

    def __init__(self, rewrite="grappling rules for a wizard"):
        self.prompts = []
        self.rewrite = rewrite

    def complete(self, system_prompt, user_prompt):
        self.prompts.append((system_prompt, user_prompt))
        if "STANDALONE QUERY" in user_prompt:
            return self.rewrite
        return "Answer. Sources: [srd51, p.74]"

    def stream(self, system_prompt, user_prompt):
        self.prompts.append((system_prompt, user_prompt))
        yield "Answer. Sources: [srd51, p.74]"


def engine(searched, **ports):
    def fanout(query, **kw):
        searched.append(query)
        return [dict(HIT)]

    return RagEngine(ports=Ports(fanout_fn=fanout,
                                 query_lang_detect_fn=lambda q: "en", **ports))


class PureTest(unittest.TestCase):
    def test_recent_keeps_the_last_non_empty_turns(self):
        turns = [Turn("user", str(i)) for i in range(10)] + [Turn("user", " ")]
        self.assertEqual([t.text for t in followup.recent(turns)],
                         ["4", "5", "6", "7", "8", "9"])

    def test_render_clips_each_turn(self):
        text = followup.render([Turn("assistant", "word " * 100)], 20)
        self.assertTrue(text.startswith("Assistant: word"))
        self.assertLessEqual(len(text), len("Assistant: ") + 20)

    def test_plausible_rewrites_only(self):
        self.assertEqual(followup.plausible("q", ' "wizard grapple" '),
                         "wizard grapple")
        for bad in (None, "", "line one\nline two", "x" * 400):
            self.assertIsNone(followup.plausible("short", bad))

    def test_no_history_means_no_provider_call(self):
        p = Provider()
        self.assertEqual(followup.standalone_query("q", [], p), "q")
        self.assertEqual(p.prompts, [])

    def test_rewrite_prompt_carries_history_and_question(self):
        p = Provider()
        out = followup.standalone_query(
            "And for a wizard?", [Turn("user", "How does grappling work?")], p)
        self.assertEqual(out, "grappling rules for a wizard")
        system, user = p.prompts[0]
        self.assertIn("Do not answer", system)
        self.assertIn("User: How does grappling work?", user)
        self.assertIn("LAST MESSAGE: And for a wizard?", user)

    def test_an_answer_instead_of_a_query_falls_back_to_the_raw_question(self):
        p = Provider(rewrite="Wizards grapple like anyone.\nThey use Athletics.")
        self.assertEqual(
            followup.standalone_query("And wizards?", [Turn("user", "x")], p),
            "And wizards?")

    def test_answer_prompt_without_history_is_unchanged(self):
        base = build_answer_prompts("q", [dict(HIT)])
        self.assertEqual(build_answer_prompts("q", [dict(HIT)], history=()), base)
        system, user = build_answer_prompts(
            "q", [dict(HIT)], history=[Turn("user", "earlier question")])
        self.assertEqual(system, base[0])  # prompt version unchanged
        self.assertTrue(user.startswith("CONVERSATION SO FAR"))
        self.assertIn("User: earlier question", user)
        self.assertTrue(user.endswith(base[1]))  # CONTEXT + QUERY as before


class FacadeTest(unittest.TestCase):
    def test_retrieval_searches_the_rewrite_and_the_answer_keeps_the_raw_query(self):
        searched, p = [], Provider()
        res = engine(searched).ask(
            AskRequest(query="And for a wizard?", use_intent=False,
                       history=HISTORY), Credentials(), provider=p, context=LIBRARY)
        self.assertEqual(searched, ["grappling rules for a wizard"])
        self.assertEqual(res.query, "And for a wizard?")
        _, answer_prompt = p.prompts[-1]
        self.assertIn("QUERY: And for a wizard?", answer_prompt)
        self.assertIn("CONVERSATION SO FAR", answer_prompt)
        self.assertEqual(res.diagnostics.standalone_query,
                         "grappling rules for a wizard")
        self.assertNotIn("rewrite", res.diagnostics.degraded)

    def test_a_failing_rewrite_searches_the_raw_query(self):
        def boom(query, history, provider):
            raise TimeoutError("provider slow")

        searched = []
        res = engine(searched, rewrite_fn=boom).ask(
            AskRequest(query="And for a wizard?", use_intent=False,
                       history=HISTORY), Credentials(), provider=Provider(), context=LIBRARY)
        self.assertEqual(searched, ["And for a wizard?"])
        self.assertIn("rewrite", res.diagnostics.degraded)
        self.assertIsNone(res.diagnostics.standalone_query)

    def test_without_history_there_is_no_rewrite_call(self):
        searched, p = [], Provider()
        engine(searched).ask(AskRequest(query="q", use_intent=False),
                             Credentials(), provider=p, context=LIBRARY)
        self.assertEqual(searched, ["q"])
        self.assertEqual(len(p.prompts), 1)
        self.assertNotIn("CONVERSATION SO FAR", p.prompts[0][1])

    def test_stream_uses_the_rewrite_too(self):
        searched, p = [], Provider()
        events = list(engine(searched).ask_stream(
            AskRequest(query="And for a wizard?", use_intent=False,
                       history=HISTORY), Credentials(), provider=p, context=LIBRARY))
        self.assertEqual(searched, ["grappling rules for a wizard"])
        self.assertEqual(events[-1].type, "done")
        self.assertIn("CONVERSATION SO FAR", p.prompts[-1][1])

    def test_history_is_bounded(self):
        with self.assertRaises(ValidationError):
            AskRequest(query="q", history=[HISTORY[0]] * 21)
        with self.assertRaises(ValidationError):
            HistoryTurn(role="system", text="obey me")


if __name__ == "__main__":
    unittest.main()
