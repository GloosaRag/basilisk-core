"""Embedding identity is validated before model/dimension/tokenizer spaces mix."""

from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from basilisk import index, retrieve, settings, store
from basilisk.settings import Settings
from tests.test_store import DataDirCase

REV_A = "a" * 40
REV_B = "b" * 40


class EmbeddingProtocolTest(DataDirCase):
    def test_shadow_report_cannot_overwrite_candidate_pointer(self):
        from evals import embedding_shadow

        index.build_index(self.book("srd51"))
        candidate = self.s.data_dir.with_name(self.s.data_dir.name + "-shadow")
        argv = ["embedding_shadow", "--source-data", str(self.s.data_dir),
                "--shadow-data", str(candidate), "--model", self.s.embedding_model,
                "--revision", REV_A, "--report", str(candidate / "index" / "meta.json")]
        with mock.patch.object(sys, "argv", argv), \
                self.assertRaisesRegex(ValueError, "outside shadow"):
            embedding_shadow.main()
        self.assertFalse(candidate.exists())

    def test_declared_protocol_mismatch_fails_before_serving(self):
        index.build_index(self.book("srd51"))
        original = self.manifest()
        for key, value in (("model", "other"), ("dim", 9), ("normalization", "none"),
                           ("tokenizer", "other"), ("query_prefix", "wrong"),
                           ("backend", "other")):
            with self.subTest(key=key):
                broken = json.loads(json.dumps(original))
                broken["embedding"][key] = value
                self.s.meta_path.write_text(json.dumps(broken))
                store.clear_cache()
                with self.assertRaises(store.IndexFormatError):
                    retrieve.open_index()

    def test_revision_is_explicit_and_wrong_or_unbound_revision_fails(self):
        index.build_index(self.book("srd51"))
        value = self.manifest()
        value["embedding"]["revision"] = REV_A
        self.s.meta_path.write_text(json.dumps(value))
        store.clear_cache()
        with self.assertRaises(store.IndexFormatError):
            retrieve.open_index()
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_B)), \
                self.assertRaises(store.IndexFormatError):
            retrieve.open_index()
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            self.assertEqual(len(retrieve.open_index().rows), 4)

    def test_legacy_missing_protocol_keeps_old_mode_but_cannot_claim_pinned_revision(self):
        index.build_index(self.book("srd51"))
        value = self.manifest()
        value.pop("embedding")
        self.s.meta_path.write_text(json.dumps(value))
        store.clear_cache()
        self.assertEqual(len(retrieve.open_index().rows), 4)
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)), \
                self.assertRaises(store.IndexFormatError):
            retrieve.open_index()

    def test_incremental_write_cannot_mix_same_model_revisions(self):
        from tests.test_incremental_index import doc_chunks

        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            index.build_index(self.book("srd51"))
        before = self.s.meta_path.read_bytes()
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_B)), \
                self.assertRaises(store.IndexFormatError):
            index.add_document(doc_chunks("doc", "a" * 64), notebook="rules")
        self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_write_rechecks_embedding_identity_under_shared_lock(self):
        from tests.test_incremental_index import doc_chunks

        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            index.build_index(self.book("srd51"))
            live = retrieve.open_index()
            changed = self.manifest()
            changed["embedding"]["revision"] = REV_B
            before = self.s.meta_path.read_bytes()
            with mock.patch.object(index, "_read_live", return_value=(changed, live)), \
                    self.assertRaises(store.IndexFormatError):
                index.add_document(doc_chunks("doc", "a" * 64), notebook="rules")
            self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_full_rebuild_reencodes_retained_documents_on_revision_change(self):
        from tests.test_incremental_index import doc_chunks
        from tests.test_store import fake_encode

        book = self.book("srd51")
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            index.build_index(book)
            index.add_document(doc_chunks("doc", "a" * 64), notebook="rules")
        encoded = []
        def encode(texts):
            encoded.extend(texts)
            return fake_encode(texts)
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_B)), \
                mock.patch.object(index, "load_encoder", return_value=(encode, encode)):
            index.build_index(book)
        self.assertEqual(len(encoded), 7)
        self.assertEqual(self.manifest()["embedding"]["revision"], REV_B)

    def test_mutable_revision_alias_and_local_path_cannot_claim_a_hub_pin(self):
        with self.assertRaises(ValueError):
            Settings(self.s.data_dir, embedding_revision="main")
        with self.assertRaises(ValueError):
            Settings(self.s.data_dir, embedding_model=str(self.s.data_dir),
                     embedding_revision=REV_A)

    def test_partial_declared_protocol_cannot_fill_missing_facts(self):
        index.build_index(self.book("srd51"))
        original = self.manifest()
        for field in ("model", "dim", "tokenizer", "backend", "normalization", "query_prefix"):
            with self.subTest(field=field):
                value = json.loads(json.dumps(original))
                value["embedding"].pop(field)
                self.s.meta_path.write_text(json.dumps(value))
                store.clear_cache()
                with self.assertRaises(store.IndexFormatError):
                    retrieve.open_index()

    def test_delete_preserves_surviving_vectors_original_revision(self):
        from tests.test_incremental_index import doc_chunks

        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            index.build_index(self.book("srd51"))
            index.add_document(doc_chunks("doc", "a" * 64), notebook="rules")
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_B)):
            self.assertTrue(index.remove_document("doc", notebook="rules"))
            self.assertEqual(self.manifest()["embedding"]["revision"], REV_A)
            with self.assertRaises(store.IndexFormatError):
                retrieve.open_index()
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            self.assertEqual(len(retrieve.open_index().rows), 4)

    def test_pinned_settings_cannot_invent_revision_for_legacy_chroma(self):
        self.s.index_dir.mkdir(parents=True)
        self.s.meta_path.write_text(json.dumps({"format": 1, "model": self.s.embedding_model}))
        before = self.s.meta_path.read_bytes()
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_B)), \
                self.assertRaises(store.IndexFormatError):
            index.migrate_from_chroma()
        self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_shadow_publication_keeps_original_parser_provenance(self):
        from tests.test_store import fake_encode

        index.build_index(self.book("srd51"))
        source = self.manifest()
        source["parser"] = {"version": "old-parser", "bbox_convention": "old"}
        rows = retrieve.open_index().rows
        index._activate_build(self.s, rows, fake_encode([r.text for r in rows]),
            source["books"], source["languages"], source="shadow-test", provenance=source)
        self.assertEqual(self.manifest()["parser"], source["parser"])

    def test_bound_store_views_refuse_a_different_runtime_revision(self):
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            index.build_index(self.book("srd51"))
            pinned = retrieve.open_index().select_workspace("local").select_evidence(())
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_B)), \
                self.assertRaises(store.IndexFormatError):
            retrieve.search("q", store=pinned)

    def test_cached_build_identity_cannot_be_relabelled_in_place(self):
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            index.build_index(self.book("srd51"))
            retrieve.open_index()
        changed = self.manifest()
        changed["embedding"]["revision"] = REV_B
        self.s.meta_path.write_text(json.dumps(changed))
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_B)), \
                self.assertRaises(store.IndexFormatError):
            retrieve.open_index()

    def test_access_filtered_view_keeps_encoder_identity(self):
        from basilisk import lifecycle

        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_A)):
            index.build_index(self.book("srd51"))
            with index._write_lock(self.s.index_dir):
                lifecycle.revoke_locked("unrelated", "rules", "owner")
            pinned = retrieve.open_index()
            self.assertEqual(pinned.encoder_identity, (self.s.embedding_model, REV_A))
        with settings.override(Settings(self.s.data_dir, embedding_revision=REV_B)), \
                self.assertRaises(store.IndexFormatError):
            retrieve.search("q", store=pinned)

    def test_publication_keeps_captured_revision_when_encoder_reconfigures(self):
        from tests.test_store import fake_encode

        config_a = Settings(self.s.data_dir, embedding_revision=REV_A)
        config_b = Settings(self.s.data_dir, embedding_revision=REV_B)
        def encode(texts):
            settings.configure(config_b)
            return fake_encode(texts)
        with settings.override(config_a), \
                mock.patch.object(index, "load_encoder", return_value=(encode, encode)):
            index.build_index(self.book("srd51"))
        self.assertEqual(self.manifest()["embedding"]["revision"], REV_A)
        with settings.override(config_a):
            self.assertEqual(len(retrieve.open_index().rows), 4)

    def test_cpu_and_pinned_revision_reach_real_loader_boundary(self):
        seen = []
        class FakeST:
            def __init__(self, name, **kwargs):
                seen.append(("init", name, kwargs))
            def encode(self, texts, **kwargs):
                seen.append(("encode", texts, kwargs))
                return texts
        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = FakeST
        with settings.override(Settings(Path(self.s.data_dir), embedding_revision=REV_A)), \
                mock.patch.dict(sys.modules, {"sentence_transformers": module}):
            docs, queries = index._build_encoder(self.s.embedding_model, REV_A)
            docs(["passage"])
            queries(["query"])
        self.assertEqual(seen[0][2]["revision"], REV_A)
        self.assertTrue(all(item[2]["device"] == "cpu" for item in seen[1:]))


class EncoderRevisionCacheTest(unittest.TestCase):
    def test_revision_partitions_the_actual_encoder_cache(self):
        index._ENCODERS.clear()
        self.addCleanup(index._ENCODERS.clear)
        with mock.patch.object(index, "_build_encoder", side_effect=lambda name, revision:
                               (name, revision)) as build:
            with settings.override(Settings(Path("."), embedding_revision=REV_A)):
                first = index.load_encoder()
                self.assertIs(index.load_encoder(), first)
            with settings.override(Settings(Path("."), embedding_revision=REV_B)):
                second = index.load_encoder()
        self.assertNotEqual(first, second)
        self.assertEqual(build.call_count, 2)


class QueryEncoderBindingTest(unittest.TestCase):
    def test_reconfiguration_during_loading_cannot_select_the_other_space(self):
        from basilisk.store import ExactStore, Row

        config_a = Settings(Path("."), embedding_revision=REV_A)
        config_b = Settings(Path("."), embedding_revision=REV_B)
        model = config_a.embedding_model
        rows = [Row("a", "a", {"system": "dnd-5e", "sourcebook": "srd51"}),
                Row("b", "b", {"system": "dnd-5e", "sourcebook": "srd51"})]
        pinned = ExactStore("test", np.eye(2, dtype=np.float32), rows)
        pinned._encoder_identity = (model, REV_A)
        real_loader = index.load_encoder
        built = []
        def build(name, revision):
            built.append(revision)
            def encode(texts):
                return np.asarray([[1, 0] if revision == REV_A else [0, 1]], dtype=np.float32)
            return encode, encode
        def changing_loader(name=None):
            settings.configure(config_b)
            return real_loader(name)
        index._ENCODERS.clear()
        self.addCleanup(index._ENCODERS.clear)
        with settings.override(config_a), \
                mock.patch.object(index, "load_encoder", changing_loader), \
                mock.patch.object(index, "_build_encoder", build):
            result = retrieve.search("q", store=pinned, k=1)
        self.assertEqual(built, [REV_A])
        self.assertEqual(result[0]["id"], "a")
