"""ExecutionContext DTOs (TZ v2 P01.M01.S01.T01).

The corpus is explicit (no "library by default"), the context is immutable
and carries no secret, and its fingerprint separates scopes. Pure models;
no index, no models.
"""

import json
import pickle
import unittest

from pydantic import ValidationError

from basilisk.api import (
    MAX_K,
    AuthorizedCorpus,
    Credentials,
    ExecutionBudget,
    ExecutionContext,
    TraceContext,
)

KEY = "fake-key-for-tests-context"


class CorpusTest(unittest.TestCase):
    def test_kind_is_required(self):
        with self.assertRaises(ValidationError):
            AuthorizedCorpus()
        with self.assertRaises(ValidationError):
            ExecutionContext(workspace="w1")

    def test_notebook_corpus_names_its_notebook_library_none(self):
        self.assertEqual(AuthorizedCorpus.of_notebook("nb-a").notebook, "nb-a")
        self.assertIsNone(AuthorizedCorpus.library().notebook)
        for bad in ({"kind": "notebook"},
                    {"kind": "library", "notebook": "nb-a"}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                AuthorizedCorpus(**bad)

    def test_notebook_id_is_validated(self):
        for bad in ("", "../nb", "a b", "nb/1", "-x", "x" * 65):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                AuthorizedCorpus.of_notebook(bad)

    def test_sources_keep_none_and_empty_apart(self):
        self.assertIsNone(AuthorizedCorpus.library().sources)
        self.assertEqual(AuthorizedCorpus.library(()).sources, ())
        self.assertEqual(
            AuthorizedCorpus.of_notebook("nb-a", ("doc-1",)).sources,
            ("doc-1",))


class ContextTest(unittest.TestCase):
    def ctx(self, **kw):
        base = {"workspace": "user:u1",
                "corpus": AuthorizedCorpus.of_notebook("nb-a")}
        return ExecutionContext(**{**base, **kw})

    def test_immutable_and_closed(self):
        ctx = self.ctx()
        with self.assertRaises(ValidationError):
            ctx.workspace = "user:u2"
        with self.assertRaises(ValidationError):
            self.ctx(api_key=KEY)
        with self.assertRaises(ValidationError):
            TraceContext(request_id="r1", authorization=KEY)

    def test_workspace_and_trace_ids_are_validated(self):
        for bad in ("", "a b", "../w", "w/1", "x" * 81):
            with self.subTest(workspace=bad), self.assertRaises(ValidationError):
                self.ctx(workspace=bad)
        self.ctx(workspace="user:018f6c1e-7b2a-7c3d-9e4f-0a1b2c3d4e5f")
        for bad in ("a b\nc", "", "a/b", "x" * 129):
            with self.subTest(trace=bad), self.assertRaises(ValidationError):
                TraceContext(request_id=bad)
        # Server request ids may start with "-" or "." (observability.py).
        for ok in ("-abc", ".1", "5f2c-9a", "job:42"):
            TraceContext(request_id=ok, job_id=ok)

    def test_budget_bounds(self):
        self.assertEqual(ExecutionBudget().max_k, MAX_K)
        for bad in ({"max_k": 0}, {"max_k": MAX_K + 1}, {"deadline_s": 0},
                    {"deadline_s": -1}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                ExecutionBudget(**bad)

    def test_local_context_is_the_library(self):
        ctx = ExecutionContext.local()
        self.assertEqual((ctx.workspace, ctx.corpus.kind), ("local", "library"))

    def test_fingerprint_separates_scopes_only(self):
        a = self.ctx()
        self.assertEqual(a.fingerprint(), self.ctx().fingerprint())
        self.assertEqual(
            a.fingerprint(),
            self.ctx(budget=ExecutionBudget(max_k=5),
                     trace=TraceContext(request_id="r1")).fingerprint())
        others = [
            self.ctx(workspace="user:u2"),
            self.ctx(corpus=AuthorizedCorpus.of_notebook("nb-b")),
            self.ctx(corpus=AuthorizedCorpus.of_notebook("nb-a", ("doc-1",))),
            self.ctx(corpus=AuthorizedCorpus.of_notebook("nb-a", ())),
            self.ctx(corpus=AuthorizedCorpus.library()),
        ]
        prints = {a.fingerprint()} | {o.fingerprint() for o in others}
        self.assertEqual(len(prints), len(others) + 1)

    def test_round_trips_as_a_job_payload(self):
        ctx = self.ctx(budget=ExecutionBudget(deadline_s=30),
                       trace=TraceContext(request_id="r1", job_id="j1"))
        payload = ctx.model_dump_json()
        self.assertEqual(ExecutionContext.model_validate_json(payload), ctx)
        # arq pickles job arguments by default.
        self.assertEqual(pickle.loads(pickle.dumps(ctx)), ctx)  # noqa: S301


class NoSecretsTest(unittest.TestCase):
    """Keys never ride in the context; Credentials never show them."""

    def test_context_has_no_field_for_a_key(self):
        def fields(model):
            out = set(model.model_fields)
            for f in model.model_fields.values():
                ann = f.annotation
                if isinstance(ann, type) and hasattr(ann, "model_fields"):
                    out |= fields(ann)
            return out

        names = fields(ExecutionContext) | fields(AuthorizedCorpus)
        for word in ("key", "secret", "token", "password", "credential"):
            self.assertFalse([n for n in names if word in n], word)

    def test_credentials_render_presence_only(self):
        creds = Credentials(gemini=KEY, groq=KEY)
        for text in (repr(creds), str(creds), f"{creds}", repr([creds])):
            self.assertNotIn(KEY, text)
        self.assertIn("gemini=set", repr(creds))

    def test_credentials_are_not_a_json_payload(self):
        with self.assertRaises(TypeError):
            json.dumps(Credentials(gemini=KEY))


if __name__ == "__main__":
    unittest.main()
