"""RagEngine runs only inside an ExecutionContext (TZ v2 P01.M01.S01.T01).

Contract: a call without a context is refused before any work; a request
asking for more than its corpus or budget grants is a ScopeError before
retrieval; and no error text, traceback or log line shows a key value.
Everything is faked through Ports and an injected provider.
"""

import logging
import time
import traceback
import unittest
from unittest import mock
from urllib.parse import quote

from basilisk import api, llm, studio
from basilisk.api import (
    AskRequest,
    AuthorizedCorpus,
    BriefRequest,
    CancelledError,
    CancelToken,
    Credentials,
    DeadlineExceededError,
    ExecutionBudget,
    ExecutionContext,
    IngestRequest,
    Ports,
    ProviderError,
    RagEngine,
    RetrievalError,
    ScopeError,
    SearchRequest,
)

KEY = "AIza-test-SECRET-0123456789"
LIBRARY = ExecutionContext.local()
HITS = [{"id": "srd51-p74-0", "text": "Grappling ...", "score": 0.9,
         "metadata": {"sourcebook": "srd51", "page": 74,
                      "page_type": "Content", "lang": "en"}}]


def in_notebook(notebook, sources=None, **budget):
    return ExecutionContext(
        workspace="user:u1",
        corpus=AuthorizedCorpus.of_notebook(notebook, sources),
        budget=ExecutionBudget(**budget))


class Fanout:
    """Records what retrieval was asked for; optionally slow or failing."""

    def __init__(self, delay=0.0, error=None):
        self.calls, self.delay, self.error = [], delay, error

    def __call__(self, query, **kw):
        self.calls.append(kw)
        time.sleep(self.delay)
        if self.error:
            raise self.error
        return list(HITS)


class Answer(llm.LLMProvider):
    model = "fake-1"

    def __init__(self, error=None):
        self.error = error

    def complete(self, system_prompt, user_prompt):
        if self.error:
            raise self.error
        return "Grappling uses Athletics. Sources: [srd51, p.74]"

    def stream(self, system_prompt, user_prompt):
        if self.error:
            raise self.error
        yield "Grappling uses Athletics. Sources: [srd51, p.74]"


def engine(fanout):
    return RagEngine(ports=Ports(fanout_fn=fanout,
                                 query_lang_detect_fn=lambda q: "en"))


def ask(**kw):
    return AskRequest(query="grapple?", use_intent=False, **kw)


class RequiredContextTest(unittest.TestCase):
    """The acceptance check: no scope, no call."""

    def calls(self, eng, context_kw):
        p = Answer()
        return {
            "search": lambda: eng.search(SearchRequest(query="q"), **context_kw),
            "ask": lambda: eng.ask(ask(), Credentials(), p, **context_kw),
            "ask_stream": lambda: eng.ask_stream(ask(), Credentials(), p,
                                                 **context_kw),
            "brief": lambda: eng.brief(BriefRequest(notebook="nb-a"),
                                       Credentials(), p, **context_kw),
            "ingest": lambda: eng.ingest(IngestRequest(notebook="nb-a"),
                                         b"%PDF-", **context_kw),
            "list_documents": lambda: eng.list_documents(**context_kw),
            "delete_document": lambda: eng.delete_document("doc-1",
                                                           **context_kw),
        }

    def test_every_data_call_needs_a_context(self):
        fanout = Fanout()
        eng = engine(fanout)
        for missing in ({}, {"context": None},
                        {"context": {"workspace": "w", "corpus": "all"}}):
            for name, call in self.calls(eng, missing).items():
                with self.subTest(call=name, context=missing), \
                        self.assertRaises(TypeError):
                    call()
        self.assertEqual(fanout.calls, [])

    def test_request_id_is_no_longer_a_parameter(self):
        with self.assertRaises(TypeError):
            engine(Fanout()).search(SearchRequest(query="q"),
                                    context=LIBRARY, request_id="r1")


class CorpusTest(unittest.TestCase):
    def test_the_request_cannot_leave_its_corpus(self):
        fanout = Fanout()
        eng = engine(fanout)
        cases = [
            (SearchRequest(query="q", notebook="nb-a"), LIBRARY),
            (SearchRequest(query="q", notebook="nb-b"), in_notebook("nb-a")),
            (SearchRequest(query="q"), in_notebook("nb-a")),
        ]
        for req, ctx in cases:
            with self.subTest(req=req.notebook, ctx=ctx.corpus.notebook), \
                    self.assertRaises(ScopeError) as cm:
                eng.search(req, context=ctx)
            self.assertEqual(cm.exception.code, "SCOPE_VIOLATION")
        with self.assertRaises(ScopeError):  # before the stream exists
            eng.ask_stream(ask(notebook="nb-b"), Credentials(), Answer(),
                           context=in_notebook("nb-a"))
        self.assertEqual(fanout.calls, [])

    def test_documents_and_briefs_need_their_notebook(self):
        eng = engine(Fanout())
        with self.assertRaises(ScopeError):
            eng.brief(BriefRequest(notebook="nb-a"), Credentials(), Answer(),
                      context=LIBRARY)
        with self.assertRaises(ScopeError):
            eng.ingest(IngestRequest(notebook="nb-b"), b"%PDF-",
                       context=in_notebook("nb-a"))
        with self.assertRaises(ScopeError):
            eng.list_documents(context=LIBRARY)
        with self.assertRaises(ScopeError):
            eng.delete_document("doc-1", context=LIBRARY)

    def test_sources_can_only_narrow_the_grant(self):
        fanout = Fanout()
        eng = engine(fanout)
        granted = in_notebook("nb-a", ("doc-1", "doc-2"))
        for asked, searched in ((None, ["doc-1", "doc-2"]),
                                (["doc-2", "doc-9"], ["doc-2"]),
                                ([], [])):
            eng.search(SearchRequest(query="q", notebook="nb-a",
                                     sources=asked, use_intent=False),
                       context=granted)
            with self.subTest(asked=asked):
                self.assertEqual(fanout.calls[-1]["sourcebooks"], searched)
                self.assertEqual(fanout.calls[-1]["notebook"], "nb-a")
        eng.search(SearchRequest(query="q", notebook="nb-a", use_intent=False),
                   context=in_notebook("nb-a", ()))
        self.assertEqual(fanout.calls[-1]["sourcebooks"], [])


class BudgetTest(unittest.TestCase):
    def test_k_over_the_budget_is_refused(self):
        fanout = Fanout()
        ctx = in_notebook("nb-a", max_k=5)
        for req in (SearchRequest(query="q", notebook="nb-a", k=6),
                    SearchRequest(query="q", notebook="nb-a", gate_k=9)):
            with self.assertRaises(ScopeError):
                engine(fanout).search(req, context=ctx)
        with self.assertRaises(ScopeError):
            engine(fanout).brief(BriefRequest(notebook="nb-a", max_passages=6),
                                 Credentials(), Answer(), context=ctx)
        self.assertEqual(fanout.calls, [])

    def test_budget_caps_the_default_k(self):
        fanout = Fanout()
        res = engine(fanout).search(
            SearchRequest(query="q", notebook="nb-a", use_intent=False),
            context=in_notebook("nb-a", max_k=3))
        self.assertEqual((res.k, res.width), (3, 3))
        self.assertEqual(fanout.calls[-1]["k"], 3)

    def test_a_default_over_the_budget_is_capped_not_refused(self):
        seen = []

        def passages(pool, ids, max_passages):
            seen.append(max_passages)
            return []

        store = mock.Mock(lexical_pool=mock.Mock(return_value=([], [])))
        with mock.patch.object(api, "open_index", return_value=store), \
                mock.patch.object(studio, "briefing_passages", passages):
            res = engine(Fanout()).brief(
                BriefRequest(notebook="nb-a"), Credentials(), Answer(),
                context=in_notebook("nb-a", max_k=10))
        self.assertEqual(seen, [10])
        self.assertTrue(res.abstained)

    def test_budget_deadline_stops_the_call(self):
        eng = engine(Fanout(delay=0.05))
        for caller in (None, CancelToken()):  # the server always passes one
            with self.subTest(caller=caller), \
                    self.assertRaises(DeadlineExceededError):
                eng.ask(ask(notebook="nb-a"), Credentials(), Answer(),
                        context=in_notebook("nb-a", deadline_s=0.01),
                        cancel=caller)

    def test_the_callers_token_still_cancels_under_a_budget(self):
        caller = CancelToken()
        caller.cancel()
        with self.assertRaises(CancelledError):
            engine(Fanout()).ask(ask(notebook="nb-a"), Credentials(), Answer(),
                                 context=in_notebook("nb-a", deadline_s=60),
                                 cancel=caller)

    def test_child_token_takes_the_earlier_deadline(self):
        parent = CancelToken(deadline_s=60)
        self.assertEqual(CancelToken(deadline_s=120, parent=parent).deadline,
                         parent.deadline)
        child = CancelToken(deadline_s=0.5, parent=parent)
        self.assertLess(child.deadline, parent.deadline)
        child.cancel()
        self.assertIsNone(parent.reason())  # the caller's token is untouched


class NoKeyLeakTest(unittest.TestCase):
    """Errors may echo a request URL; the key must not come out."""

    def setUp(self):
        self.records = []

        class Keep(logging.Handler):
            def emit(handler, record):
                self.records.append(handler.format(record))

        self.handler = Keep(level=logging.DEBUG)
        root = logging.getLogger()
        self.old_level = root.level
        root.setLevel(logging.DEBUG)
        root.addHandler(self.handler)
        self.addCleanup(root.removeHandler, self.handler)
        self.addCleanup(root.setLevel, self.old_level)

    def assert_clean(self, error, original):
        text = "".join(traceback.format_exception(error))
        self.assertNotIn(KEY, text)
        self.assertNotIn(KEY, str(error))
        self.assertIn("[redacted]", str(error))
        # Nothing links back to the original: no cause, no context, and its
        # frames are dropped (frame-capturing tools cannot reach the key).
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        self.assertIsNone(original.__traceback__)
        tb = error.__traceback__
        while tb is not None:
            for name, value in tb.tb_frame.f_locals.items():
                self.assertNotIn(KEY, repr(value), name)
            tb = tb.tb_next
        for line in self.records:
            self.assertNotIn(KEY, line)

    def test_provider_error_is_redacted_in_ask_and_stream(self):
        leaky = RuntimeError(f"400 for https://x/v1?key={KEY}")
        creds = Credentials(gemini=KEY)
        with self.assertRaises(ProviderError) as cm:
            engine(Fanout()).ask(ask(), creds, Answer(leaky), context=LIBRARY)
        self.assert_clean(cm.exception, leaky)
        leaky = RuntimeError(f"400 for https://x/v1?key={KEY}")
        with self.assertRaises(ProviderError) as cm:
            list(engine(Fanout()).ask_stream(ask(), creds, Answer(leaky),
                                             context=LIBRARY))
        self.assert_clean(cm.exception, leaky)

    def test_url_encoded_key_is_redacted(self):
        key = "sk/test+SECRET=01"
        leaky = RuntimeError(f"GET https://x/?key={quote(key, safe='')}")
        with self.assertRaises(ProviderError) as cm:
            engine(Fanout()).ask(ask(), Credentials(gemini=key), Answer(leaky),
                                 context=LIBRARY)
        self.assertNotIn(quote(key, safe=""), str(cm.exception))
        self.assertIn("[redacted]", str(cm.exception))

    def test_retrieval_error_is_redacted(self):
        leaky = RuntimeError(f"judge said no to {KEY}")
        with self.assertRaises(RetrievalError) as cm:
            engine(Fanout(error=leaky)).search(
                SearchRequest(query="q", use_intent=False),
                Credentials(typesafe=KEY), context=LIBRARY)
        self.assert_clean(cm.exception, leaky)

    def test_an_error_without_a_key_keeps_its_cause(self):
        plain = RuntimeError("upstream 503")
        with self.assertRaises(ProviderError) as cm:
            engine(Fanout()).ask(ask(), Credentials(gemini=KEY), Answer(plain),
                                 context=LIBRARY)
        self.assertIs(cm.exception.__cause__, plain)
        self.assertEqual(str(cm.exception), "RuntimeError: upstream 503")

    def test_context_and_results_carry_no_key(self):
        res = engine(Fanout()).ask(ask(), Credentials(gemini=KEY), Answer(),
                                   context=LIBRARY)
        self.assertNotIn(KEY, res.model_dump_json())
        self.assertNotIn(KEY, LIBRARY.model_dump_json())


if __name__ == "__main__":
    unittest.main()
