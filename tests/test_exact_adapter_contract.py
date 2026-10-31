"""Selected format2 backend: real file writes and dense/lexical/count parity."""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from unittest import mock

from basilisk import index, retrieve
from basilisk.evidence import EvidenceFilter, SourceVersion
from basilisk.rulesets import RulesetRef
from basilisk.store import IndexFormatError
from tests.test_store import DataDirCase, fake_encode


class ExactAdapterContract(DataDirCase):
    def chunks(self, source="alpha", *, edition="2014", visibility="public", parser="p1"):
        return [{"text": text, "system": "dnd-5e", "sourcebook": source,
                 "doc_id": source, "doc_sha256": "a" * 64, "source_version": "a" * 64,
                 "chunk_id": f"{source}-{i}", "page": i + 1, "page_type": page_type,
                 "edition": edition, "visibility": visibility, "parser_version": parser,
                 "valid_from": "2020-01-01", "valid_until": "2030-01-01",
                 "bbox": [1.2345678912345678, 2, 3, 4], "locator": {"line": [i + 1]},
                 "section_path": ["Spell", source]}
                for i, (text, page_type) in enumerate((
                    ("uniqueflare thunder crimson", "Content"),
                    ("orchid river valley", "Content"), ("tower mountain garden", "TOC")))]

    def upsert(self, source="alpha", *, workspace="owner", notebook="rules", parser="p1"):
        return index.add_document(self.chunks(source, parser=parser), notebook=notebook,
            workspace=workspace, info={"parser_version": parser, "chunker_version": "800/120"})

    def view(self, workspace="owner", filters=()):
        return retrieve.open_index().select_workspace(workspace).select_evidence(filters)

    def kwargs(self, **changes):
        return dict(notebook="rules", system="dnd-5e", sourcebooks=None,
                    content_only=False) | changes

    def assert_parity(self, view, **changes):
        kwargs = self.kwargs(**changes)
        count = view.count(**kwargs)
        pool, ids = view.lexical_pool(**kwargs)
        dense = view.search(fake_encode(["uniqueflare"])[0], k=100, **kwargs)
        self.assertEqual(count, len(pool))
        self.assertEqual(count, len(ids))
        self.assertEqual(set(ids), {hit["id"] for hit in dense})
        return ids

    def test_count_is_scoped_required_and_agrees_with_both_retrieval_halves(self):
        self.upsert()
        self.upsert("foreign", workspace="other")
        view = self.view()
        self.assertEqual(len(self.assert_parity(view)), 3)
        self.assertEqual(len(self.assert_parity(view, content_only=True)), 2)
        for changes in ({"sourcebooks": []}, {"sourcebooks": ["unknown"]},
                        {"sourcebooks": ["foreign"]}, {"notebook": None},
                        {"notebook": "unknown"}, {"system": "other"}):
            with self.subTest(changes=changes):
                self.assertEqual(self.assert_parity(view, **changes), [])
        with self.assertRaises(TypeError):
            view.count(system=None, sourcebooks=None, content_only=False)

    def test_evidence_intersections_count_the_same_exact_versions(self):
        self.upsert()
        allowed = EvidenceFilter(visibility=("public",),
            ruleset=RulesetRef(system="dnd-5e", edition="2014"),
            versions=(SourceVersion(source_id="alpha", version="a" * 64),),
            as_of=date(2026, 10, 31))
        self.assertEqual(len(self.assert_parity(self.view(filters=(allowed,)))), 3)
        for deny in (EvidenceFilter(visibility=()), EvidenceFilter(visibility=("dm",)),
                     EvidenceFilter(versions=(SourceVersion(source_id="alpha", version="b"),)),
                     EvidenceFilter(ruleset=RulesetRef(system="dnd-5e", edition="2024")),
                     EvidenceFilter(as_of=date(2040, 1, 1))):
            with self.subTest(deny=deny):
                self.assertEqual(self.assert_parity(self.view(filters=(allowed, deny))), [])

    def test_upsert_replay_does_not_encode_or_publish_again(self):
        first = self.upsert()
        version = self.view().version
        with mock.patch.object(index, "load_encoder", side_effect=AssertionError("re-encoded")):
            replay = self.upsert()
        self.assertTrue(first.created)
        self.assertFalse(replay.created)
        self.assertEqual(replay.doc_id, first.doc_id)
        self.assertEqual(self.view().version, version)
        self.assertEqual(len(self.assert_parity(self.view())), 3)

    def test_parser_version_upsert_replaces_rows_with_one_new_build(self):
        self.upsert()
        pinned = self.view()
        self.upsert(parser="p2")
        current = self.view()
        self.assertNotEqual(pinned.version, current.version)
        self.assertEqual(self.assert_parity(pinned), self.assert_parity(current))
        self.assertEqual({row.metadata["parser_version"] for row in pinned.rows}, {"p1"})
        self.assertEqual({row.metadata["parser_version"] for row in current.rows}, {"p2"})

    def test_failed_upsert_preserves_active_version_and_counts(self):
        self.upsert()
        before = self.s.meta_path.read_bytes()
        with mock.patch.object(index, "load_encoder", side_effect=RuntimeError("encoder outage")), \
                self.assertRaises(RuntimeError):
            self.upsert(parser="p2")
        self.assertEqual(self.s.meta_path.read_bytes(), before)
        self.assertEqual(len(self.assert_parity(self.view())), 3)

    def test_sparse_votes_and_cache_do_not_survive_scoped_deletion(self):
        self.upsert()
        self.upsert("foreign", workspace="other")
        kwargs = self.kwargs()
        hits = retrieve.hybrid_search("uniqueflare", k=10, depth=10,
                                      store=self.view(), **kwargs)
        self.assertEqual({h["id"] for h in hits if "bm25" in h["rank_sources"]}, {"alpha-0"})
        self.assertFalse(index.remove_document("alpha", notebook="wrong", workspace="owner"))
        self.assertFalse(index.remove_document("alpha", notebook="rules", workspace="other"))
        self.assertTrue(index.remove_document("alpha", notebook="rules", workspace="owner"))
        self.assertFalse(index.remove_document("alpha", notebook="rules", workspace="owner"))
        self.assertEqual(self.assert_parity(self.view()), [])
        self.assertEqual(retrieve.hybrid_search("uniqueflare", store=self.view(), **kwargs), [])
        self.assertEqual(len(self.assert_parity(self.view("other"))), 3)

    def test_no_sparse_signal_has_no_phantom_votes(self):
        self.upsert()
        hits = retrieve.hybrid_search("невідомеслово", k=10, store=self.view(), **self.kwargs())
        self.assertTrue(hits)
        self.assertTrue(all(h["score_kind"] == "cosine" and "bm25" not in h["rank_sources"]
                            for h in hits))

    def test_nested_metadata_from_dense_and_lexical_cannot_mutate_the_store(self):
        self.upsert()
        view = self.view()
        original_rows = deepcopy(view.rows)
        dense = view.search(fake_encode(["uniqueflare"])[0], k=10, **self.kwargs())
        dense[0]["metadata"]["bbox"][0] = 999
        dense[0]["metadata"]["locator"]["line"].append(999)
        pool, _ = view.lexical_pool(**self.kwargs())
        pool[1]["section_path"].append("forged")
        self.assertEqual(view.rows, original_rows)
        warmed = retrieve.hybrid_search("uniqueflare", store=view, **self.kwargs())
        warmed[0]["metadata"]["bbox"][0] = 999
        replay = retrieve.hybrid_search("uniqueflare", store=view, **self.kwargs())
        self.assertTrue(all(hit["metadata"]["bbox"][0] != 999 for hit in replay))
        self.assertEqual(view.rows, original_rows)

    def test_wrong_model_never_serves_a_count_from_the_other_vector_space(self):
        self.upsert()
        from basilisk.settings import Settings, override

        with override(Settings(data_dir=self.s.data_dir, embedding_model="other-model")), \
                self.assertRaises(IndexFormatError):
            self.view()
