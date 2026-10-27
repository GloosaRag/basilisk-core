"""Pipeline-level invariants (TZ C11.5, audit CORE-25).

The real pipeline runs here: pipeline.retrieve()/run_query() with the
real fanout_search and a translator stub that visibly translates. Only
the leaves are recorders — the inner search, the Jev gate and the LLM
provider — so a pipeline that leaks the translated query into the gate
or the answer prompt fails these tests (checked by mutation), unlike a
test that calls a fake gate with the raw query itself.
"""

import unittest
from unittest.mock import patch

from basilisk import llm, pipeline, retrieve

RAW = "як працює захоплення"
BOOKS = ["srd51", "phb_ru"]
LANGS = {"srd51": "en", "phb_ru": "ru"}


class VisibleTranslator:
    """uk -> xx becomes '<xx> text': any leak is easy to spot."""

    def translate(self, text, src, tgt):
        return f"<{tgt}> {text}"


class Provider(llm.LLMProvider):
    model = "fake"

    def __init__(self):
        self.prompts = []

    def complete(self, system_prompt, user_prompt):
        self.prompts.append(user_prompt)
        return "answer"


class Leaves:
    """Recording inner search + gate."""

    def __init__(self):
        self.searches, self.gate_calls = [], []

    def search(self, query, k=5, **kw):
        self.searches.append({"query": query, "k": k, **kw})
        book = kw["sourcebooks"][0]
        return [{"id": f"{book}-{len(self.searches)}-{i}", "text": f"{book} {i}",
                 "metadata": {"sourcebook": book, "page": i}, "score": 1.0,
                 "page": i} for i in range(k)]

    def gate(self, query, hits):
        self.gate_calls.append({"query": query, "n": len(hits)})
        return [{"hit": h, "route": "include"} for h in hits]


def options(leaves, **kw):
    return pipeline.QueryOptions(
        use_intent=False, use_gate=True, gate_fn=leaves.gate,
        translator=VisibleTranslator(), lang_map=dict(LANGS),
        query_lang_detect_fn=lambda q: "uk", **kw)


class PipelineInvariantTest(unittest.TestCase):
    def setUp(self):
        self.leaves = Leaves()
        for target, obj, value in (
                ("hybrid_search", pipeline, self.leaves.search),
                ("_sourcebooks", retrieve, lambda system=None: list(BOOKS))):
            patcher = patch.object(obj, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_retrieval_is_translated_but_the_gate_gets_the_raw_query(self):
        pipeline.retrieve(RAW, options(self.leaves))
        queries = {s["query"] for s in self.leaves.searches}
        self.assertEqual(queries, {f"<en> {RAW}", f"<ru> {RAW}"})
        self.assertEqual([g["query"] for g in self.leaves.gate_calls], [RAW])

    def test_the_answer_prompt_gets_the_raw_query(self):
        provider = Provider()
        pipeline.run_query(RAW, provider, options(self.leaves))
        (prompt,) = provider.prompts
        self.assertIn(RAW, prompt)
        self.assertNotIn("<en>", prompt)
        self.assertNotIn("<ru>", prompt)

    def test_width_is_split_not_multiplied_across_languages(self):
        res = pipeline.retrieve(RAW, options(self.leaves))
        self.assertEqual(sum(s["k"] for s in self.leaves.searches), res.width)
        self.assertEqual(self.leaves.gate_calls[0]["n"], res.width)

    def test_empty_or_unknown_book_filter_is_an_honest_empty(self):
        for books in ([], ["nope"]):
            res = pipeline.retrieve(RAW, options(self.leaves, sourcebooks=books))
            self.assertEqual(res.hits, [], books)
        self.assertEqual(self.leaves.searches, [])


if __name__ == "__main__":
    unittest.main()
