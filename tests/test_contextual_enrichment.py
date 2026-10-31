"""Generated ranking data never becomes citation evidence or another scope's context."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from basilisk import enrichment, retrieve, store


class ContextualEnrichmentTest(unittest.TestCase):
    def test_private_experiment_output_cannot_be_inside_repository(self):
        from evals import contextual_shadow

        target = Path(contextual_shadow.__file__).resolve().parents[1] / "no-context-output"
        argv = ["contextual_shadow", "--source-data", "/tmp/no-primary-read",
                "--output", str(target)]
        with mock.patch.object(sys, "argv", argv), \
                self.assertRaisesRegex(ValueError, "outside repository"):
            contextual_shadow.main()
        self.assertFalse(target.exists())

    def test_local_model_alias_cannot_claim_a_hub_pin(self):
        from evals import contextual_shadow

        argv = ["contextual_shadow", "--source-data", "/tmp/no-primary-read",
                "--output", "/tmp/no-context-output"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(Path, "exists",
                                  lambda path: str(path) == contextual_shadow.MODEL), \
                self.assertRaisesRegex(ValueError, "local model directory"):
            contextual_shadow.main()

    def row(self):
        return store.Row("raw-1", "The original book says nothing about the invented needle.",
            {"sourcebook": "synthetic", "page": 7, "workspace": "a", "notebook": "n",
             "source_version": "v1", "access_revision": 2, "system": "dnd-5e"})

    def enriched(self):
        return enrichment.attach(self.row(), "GENERATED_MARKER", model="local/fake",
            revision="a" * 40, input_tokens=32, output_tokens=3)

    def test_generated_text_is_separate_and_original_is_unchanged(self):
        original = self.row()
        enriched = self.enriched()
        self.assertEqual(enriched.id, original.id)
        self.assertEqual(enriched.text, original.text)
        self.assertNotIn(enrichment.CONTEXT_FIELD, original.metadata)
        self.assertIn("GENERATED_MARKER", enrichment.ranking_text(enriched))
        self.assertEqual(enrichment.citation_row(enriched), original)

    def test_scope_locator_version_and_text_changes_invalidate_context(self):
        enriched = self.enriched()
        changes = ({"workspace": "b"}, {"notebook": "other"}, {"source_version": "v2"},
                   {"access_revision": 3}, {"page": 8}, {"sourcebook": "foreign"})
        for change in changes:
            with self.subTest(change=change):
                changed = dataclasses.replace(enriched, metadata={**enriched.metadata, **change})
                self.assertEqual(enrichment.ranking_text(changed), changed.text)
        for changed in (dataclasses.replace(enriched, id="other"),
                        dataclasses.replace(enriched, text="new raw text")):
            self.assertEqual(enrichment.ranking_text(changed), changed.text)

    def test_partial_unknown_or_overbudget_context_is_ignored(self):
        enriched = self.enriched()
        record = enriched.metadata[enrichment.CONTEXT_FIELD]
        for changed in ({}, {**record, "prompt_version": "v99"},
                        {**record, "text": "x" * 513}, {**record, "input_tokens": 513},
                        {**record, "output_tokens": 65}, {**record, "privacy": "hosted"}):
            row = dataclasses.replace(enriched,
                metadata={**enriched.metadata, enrichment.CONTEXT_FIELD: changed})
            self.assertEqual(enrichment.ranking_text(row), row.text)

    def test_bm25_ranks_generated_signal_but_returns_only_raw_scoped_pool(self):
        from evals.contextual_shadow import contextual_bm25

        raw = enrichment.citation_row(self.enriched())
        others = [store.Row(str(i), text, {**raw.metadata, "page": i})
                  for i, text in enumerate(("weather temperature", "shield defense"), 10)]
        foreign = store.Row("foreign", "never in pool", {**raw.metadata, "notebook": "other"})
        rows = [raw, *others, foreign]
        live = store.ExactStore("context-bm25-contract", np.eye(4, dtype=np.float32), rows)
        inputs = {row.id: row.text for row in rows}
        inputs[raw.id] = "distinctivemarker " + raw.text
        inputs[foreign.id] = "foreignsecret"
        bm25, pool, ids = contextual_bm25(live, inputs, None, None, False, notebook="n")
        scores = bm25.get_scores(retrieve._tokenize("distinctivemarker"))
        self.assertGreater(scores[0], max(scores[1:]))
        self.assertEqual(ids, [row.id for row in rows[:-1]])
        self.assertEqual(pool[0]["text"], raw.text)
        self.assertNotIn("distinctivemarker", str(pool))
        self.assertNotIn("foreignsecret", str(pool))

    def test_raw_citation_pool_and_dense_hits_do_not_contain_generated_context(self):
        from basilisk import llm

        canonical = enrichment.citation_row(self.enriched())
        index = store.ExactStore("synthetic-context-shadow", np.asarray([[1, 0]],
            dtype=np.float32), [canonical])
        pool, _ = index.lexical_pool(notebook="n", system=None, sourcebooks=None,
                                    content_only=False)
        hits = index.search(np.asarray([1, 0], dtype=np.float32), notebook="n",
                            system=None, sourcebooks=None, content_only=False, k=1)
        self.assertEqual(pool[0]["text"], self.row().text)
        self.assertEqual(hits[0]["text"], self.row().text)
        self.assertNotIn(enrichment.CONTEXT_FIELD, hits[0]["metadata"])
        _, prompt = llm.build_answer_prompts("question", hits)
        self.assertIn(self.row().text, prompt)
        self.assertNotIn("GENERATED_MARKER", prompt)
        self.assertEqual(index.lexical_pool(notebook="foreign", system=None,
            sourcebooks=None, content_only=False), ([], []))

    def tearDown(self):
        retrieve._BM25_CACHE.clear()
