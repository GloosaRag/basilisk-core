"""Guard the benchmark's filter parity and measurement integrity, no services."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
from evals.vector_stores import (
    Bridge,
    Exact,
    Qdrant,
    Scope,
    chroma_where,
    latency,
    loopback_options,
    normalized,
    pg_where,
    qdrant_where,
    verify_persistence,
)

from basilisk.store import ExactStore, Row


class VectorBenchmarkTests(unittest.TestCase):
    def test_flat_filter_facts_match_core_oracle(self):
        scope = Scope(version="v1")
        base = dict(workspace="alpha", notebook="rules", system="dnd-5e",
                    sourcebook="srd51", visibility="public", edition="2014",
                    source_version="v1", valid_from="2020-01-01", valid_until=None)
        changes = ({}, {"workspace": "beta"}, {"notebook": "elsewhere"},
                   {"system": "other"}, {"visibility": "dm"}, {"edition": None},
                   {"edition": "2024"}, {"source_version": "v2"},
                   {"valid_from": "invalid"}, {"valid_from": ""},
                   {"valid_from": "2030-01-01"}, {"valid_until": "2025-01-01"},
                   {"valid_from": "2030-01-01", "valid_until": "2020-01-01"},
                   {"valid_from": "2026-10-31", "valid_until": "2026-10-31"},
                   {"page_type": "Index"}, {"source_version": None, "doc_sha256": "v1"})
        for change in changes:
            with self.subTest(change=change):
                row = Row("a", "private passage", base | change)
                store = ExactStore("build", np.array([[1.0]], dtype=np.float32), [row])
                view = store.select_workspace(scope.workspace).select_evidence((scope.evidence(),))
                pool, _ = view.lexical_pool(notebook=scope.notebook, system=scope.system,
                    sourcebooks=scope.sources, content_only=scope.content_only)
                flat = normalized(row, 0)
                match = (all(flat[key] == value for key, value in scope.equalities().items())
                    and all(flat[key] in values for key, values in scope.memberships().items())
                    and flat["from_day"] <= scope.day <= flat["until_day"])
                self.assertEqual(bool(pool), match)

    def test_unknown_and_empty_memberships_remain_narrow(self):
        self.assertFalse(Scope(sources=None, visibility=None).empty())
        self.assertTrue(Scope(sources=()).empty())
        self.assertTrue(Scope(visibility=()).empty())
        self.assertFalse(Scope(sources=("unknown",)).empty())
        for scope in (Scope(sources=()), Scope(visibility=())):
            sql, params = pg_where(scope)
            self.assertIn("ANY(%s)", sql)
            self.assertIn([], params)

    def test_compilers_preserve_every_dimension(self):
        scope = Scope(sources=("srd51",), version="v2")
        chroma = chroma_where(scope)["$and"]
        qdrant = qdrant_where(scope)["must"]
        for key in ("workspace", "notebook", "system", "edition", "sourcebook", "visibility",
                    "source_version", "content", "date_valid", "from_day", "until_day"):
            self.assertTrue(any(key in term for term in chroma))
            self.assertTrue(any(term["key"] == key for term in qdrant))
        self.assertEqual(scope.evidence().as_of, date(2026, 10, 31))

    def test_sql_values_are_parameters(self):
        injected = "alpha' OR true--"
        sql, params = pg_where(Scope(workspace=injected))
        self.assertNotIn(injected, sql)
        self.assertIn(injected, params)
        self.assertEqual(sql.count("%s"), len(params))

    def test_cache_identity_does_not_collapse_scope_permutations(self):
        left = Scope(workspace="alpha", notebook="beta")
        right = replace(left, workspace="beta", notebook="alpha")
        self.assertNotEqual(Bridge(None, left, 0).selection_key,
                            Bridge(None, right, 0).selection_key)
        self.assertNotEqual(Bridge(None, left, 0).version, Bridge(None, left, 1).version)

    def test_exact_manifest_can_reopen_after_scoped_delete(self):
        base = dict(notebook="rules", system="dnd-5e", sourcebook="srd51",
                    visibility="public", edition="2014")
        rows = [Row("a", "alpha", base | {"workspace": "alpha"}),
                Row("b", "beta", base | {"workspace": "beta"})]
        with tempfile.TemporaryDirectory() as directory:
            backend = Exact(Path(directory), rows, np.eye(2, dtype=np.float32))
            self.assertEqual([r.id for r in backend.pool(Scope())], ["a"])
            backend.delete()
            backend.reopen()
            self.assertEqual(backend.pool(Scope()), [])
            self.assertEqual([r.id for r in backend.pool(Scope(workspace="beta"))], ["b"])

    def test_loopback_address_cannot_be_overridden(self):
        self.assertEqual(loopback_options({"host": "localhost"})["hostaddr"], "127.0.0.1")
        self.assertEqual(loopback_options({"host": "::1"})["hostaddr"], "::1")
        for options in ({"host": "remote"}, {"host": "localhost", "hostaddr": "192.0.2.1"},
                        {"host": "127.0.0.1,remote"}, {"service": "remote"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                loopback_options(options)

    def test_persistence_rejects_missing_or_corrupted_retained_workspace(self):
        meta = dict(workspace="beta", notebook="rules", system="dnd-5e",
                    sourcebook="srd51", edition="2014", visibility="public")
        row = Row("beta", "original", meta)
        oracle = ExactStore("build", np.array([[1.0]], dtype=np.float32), [row])

        class Missing:
            def pool(self, scope):
                return []

            def dense(self, scope, vector, k):
                return []

        class Corrupted(Missing):
            def pool(self, scope):
                return [Row("beta", "corrupted", meta)] if scope.workspace == "beta" else []

        for backend in (Missing(), Corrupted()):
            with self.subTest(backend=type(backend).__name__), self.assertRaises(AssertionError):
                verify_persistence(backend, oracle, np.array([1.0], dtype=np.float32))

    def test_qdrant_original_metadata_preserves_precision_and_nulls(self):
        metadata = {"bbox": [1.2345678912345678], "valid_until": None}
        point = {"payload": {"chunk_id": "a", "text": "passage",
                             "original": json.dumps(metadata)}}
        self.assertEqual(Qdrant.row(point), Row("a", "passage", metadata))

    def test_latency_nearest_rank_and_sample_count(self):
        result = latency(list(range(1, 21)))
        self.assertEqual(result, {"p50_ms": 10.5, "p95_ms": 19, "samples": 20})


if __name__ == "__main__":
    unittest.main()
