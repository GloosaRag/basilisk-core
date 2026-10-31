"""Versioned chunk replay and same-corpus atomic cutover on real temp files."""

from __future__ import annotations

import contextlib
import io
from unittest import mock

import numpy as np

from basilisk import index, retrieve, store
from tests.test_store import DataDirCase


class SnapshotReplayTest(DataDirCase):
    def test_replay_is_staged_and_verified_before_explicit_cutover(self):
        from basilisk.snapshots import activate_checkpoint, checkpoint, stage_replay

        original = index.build_index(self.book("srd51", 6))
        checkpoint(expected_build=original)
        old = self.manifest()
        target = stage_replay(original, expected_build=original)
        self.assertNotEqual(target, original)
        self.assertEqual(self.manifest(), old)
        self.assertEqual(activate_checkpoint(target, expected_build=original), target)
        self.assertEqual(self.manifest()["content_hash"], old["content_hash"])
        self.assertEqual(self.manifest()["chunk_ids"], old["chunk_ids"])
        self.assertEqual(activate_checkpoint(original, expected_build=target), original)
        self.assertEqual(retrieve.open_index().version, original)

    def test_corrupt_checkpoint_rows_fail_before_replay_and_keep_active_pointer(self):
        from basilisk.snapshots import checkpoint, stage_replay

        original = index.build_index(self.book("srd51"))
        checkpoint(expected_build=original)
        before = self.s.meta_path.read_bytes()
        path = store.build_dir(self.s.index_dir, original) / store.CHUNKS_FILE
        path.write_bytes(path.read_bytes().replace(b"grapple", b"forged!"))
        backup = self.s.index_dir / "checkpoints" / original / store.CHUNKS_FILE
        backup.write_bytes(path.read_bytes())
        with self.assertRaises(store.IndexFormatError):
            stage_replay(original, expected_build=original)
        self.assertEqual(self.s.meta_path.read_bytes(), before)
        store.clear_cache()
        with self.assertRaises(store.IndexFormatError):
            retrieve.open_index()

    def test_replay_can_restore_missing_vectors_from_versioned_chunks(self):
        from basilisk.snapshots import activate_checkpoint, checkpoint, stage_replay

        original = index.build_index(self.book("srd51"))
        checkpoint(expected_build=original)
        (store.build_dir(self.s.index_dir, original) / store.VECTORS_FILE).unlink()
        store.clear_cache()
        target = stage_replay(original, expected_build=original)
        activate_checkpoint(target, expected_build=original)
        self.assertEqual(retrieve.open_index().version, target)

    def test_stale_expected_pointer_cannot_overwrite_another_writer(self):
        from basilisk.snapshots import activate_checkpoint, checkpoint, stage_replay

        original = index.build_index(self.book("srd51"))
        checkpoint(expected_build=original)
        target = stage_replay(original, expected_build=original)
        newer = index.build_index(self.book("srd51", 5))
        before = self.s.meta_path.read_bytes()
        with self.assertRaises(store.IndexFormatError):
            activate_checkpoint(target, expected_build=original)
        self.assertEqual(self.s.meta_path.read_bytes(), before)
        self.assertEqual(retrieve.open_index().version, newer)

    def test_encoder_or_sample_failure_cannot_activate_staged_data(self):
        from basilisk.snapshots import checkpoint, stage_replay

        original = index.build_index(self.book("srd51"))
        checkpoint(expected_build=original)
        before = self.s.meta_path.read_bytes()
        with mock.patch.object(index, "load_encoder", side_effect=RuntimeError("outage")), \
                self.assertRaises(RuntimeError):
            stage_replay(original, expected_build=original)
        self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_historical_replay_keeps_revocations_and_direct_rollback_rejects_them(self):
        from basilisk.snapshots import activate_checkpoint, checkpoint, stage_replay
        from tests.test_incremental_index import doc_chunks

        index.build_index(self.book("srd51", 4))
        index.add_document(doc_chunks("alpha", "a" * 64), notebook="rules", workspace="owner")
        original = self.manifest()["build"]
        checkpoint(expected_build=original)
        self.assertTrue(index.remove_document("alpha", notebook="rules", workspace="owner"))
        active = self.manifest()["build"]
        with self.assertRaises(store.IndexFormatError):
            activate_checkpoint(original, expected_build=active)
        target = stage_replay(original, expected_build=active)
        activate_checkpoint(target, expected_build=active)
        self.assertEqual(len(retrieve.open_index().rows), 4)
        self.assertNotIn("alpha", self.manifest()["documents"])

    def test_post_switch_sync_error_still_leaves_one_complete_verified_build(self):
        index.build_index(self.book("srd51", 4))
        old = self.manifest()["build"]
        with mock.patch.object(store, "_sync_directory", side_effect=OSError("sync failure")), \
                self.assertRaises(OSError):
            index.build_index(self.book("phb", 3))
        fresh = retrieve.open_index()
        self.assertNotEqual(fresh.version, old)
        self.assertEqual(len(fresh.rows), 3)
        self.assertEqual({row.metadata["sourcebook"] for row in fresh.rows}, {"phb"})

    def test_replay_rejects_bad_sample_ranking_without_switching(self):
        from basilisk.snapshots import checkpoint, stage_replay
        from tests.test_store import fake_encode

        original = index.build_index(self.book("srd51", 24))
        checkpoint(expected_build=original)
        before = self.s.meta_path.read_bytes()
        def wrong_vectors(texts):
            return np.roll(fake_encode(texts), 12, axis=0)
        with mock.patch.object(index, "load_encoder", return_value=(wrong_vectors, wrong_vectors)
                ), \
                self.assertRaises(store.IndexFormatError):
            stage_replay(original, expected_build=original)
        self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_local_cli_requires_expected_identity_and_routes_replay_cutover(self):
        from basilisk import cli

        original = index.build_index(self.book("srd51"))
        def run(*args):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch("dotenv.load_dotenv"), contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err):
                code = cli.main(["index", *args])
            return code, out.getvalue().strip(), err.getvalue()
        self.assertEqual(run("--checkpoint")[0], 2)
        self.assertEqual(run("--checkpoint", "--expect-build", original)[:2], (0, original))
        code, target, _ = run("--replay-build", original, "--expect-build", original)
        self.assertEqual(code, 0)
        self.assertEqual(self.manifest()["build"], original)
        self.assertEqual(run("--activate-build", target, "--expect-build", original)[:2],
                         (0, target))
        code, _, error = run("--activate-build", original, "--expect-build", original)
        self.assertEqual(code, 3)
        self.assertNotIn("Traceback", error)

    def test_retained_checkpoint_survives_gc_and_lost_live_chunks(self):
        from basilisk.snapshots import activate_checkpoint, checkpoint, stage_replay

        original = index.build_index(self.book("srd51", 6))
        checkpoint(expected_build=original)
        replay = stage_replay(original, expected_build=original)
        activate_checkpoint(replay, expected_build=original)
        third = stage_replay(replay, expected_build=replay)
        activate_checkpoint(third, expected_build=replay)
        store.prune_builds(self.s.index_dir, [third])
        self.assertFalse(store.build_dir(self.s.index_dir, original).exists())
        (store.build_dir(self.s.index_dir, third) / store.CHUNKS_FILE).unlink()
        recovered = stage_replay(original, expected_build=third)
        activate_checkpoint(recovered, expected_build=third)
        self.assertEqual(len(retrieve.open_index().rows), 6)

    def test_rebuild_cannot_launder_corrupted_carried_document(self):
        from tests.test_incremental_index import doc_chunks

        book = self.book("srd51", 4)
        index.build_index(book)
        index.add_document(doc_chunks("alpha", "a" * 64), notebook="rules", workspace="owner")
        from basilisk.snapshots import checkpoint

        checkpoint(expected_build=self.manifest()["build"])
        before = self.s.meta_path.read_bytes()
        root = store.build_dir(self.s.index_dir, self.manifest()["build"])
        path = root / store.CHUNKS_FILE
        path.write_bytes(path.read_bytes().replace(b"alpha grapple", b"alpha altered"))
        with self.assertRaises(store.IndexFormatError):
            index.build_index(book)
        self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_corrupt_archive_json_shape_is_a_handled_cli_error(self):
        from basilisk import cli
        from basilisk.snapshots import checkpoint

        original = index.build_index(self.book("srd51"))
        checkpoint(expected_build=original)
        archive = self.s.index_dir / "checkpoints" / original / "manifest.json"
        archive.write_text("[]")
        before = self.s.meta_path.read_bytes()
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("dotenv.load_dotenv"), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["index", "--replay-build", original, "--expect-build", original])
        self.assertEqual(code, 3)
        self.assertNotIn("Traceback", err.getvalue())
        self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_lost_ledger_cannot_resurrect_revoked_sources(self):
        from basilisk import lifecycle
        from basilisk.snapshots import checkpoint, stage_replay
        from tests.test_incremental_index import doc_chunks

        index.build_index(self.book("srd51", 4))
        index.add_document(doc_chunks("alpha", "a" * 64), notebook="rules", workspace="owner")
        original = self.manifest()["build"]
        checkpoint(expected_build=original)
        with index._write_lock(self.s.index_dir):
            lifecycle.revoke_locked("alpha", "rules", "owner")
        self.assertFalse(any(row.metadata.get("sourcebook") == "alpha"
                             for row in retrieve.open_index().rows))
        (self.s.index_dir / "source-access.json").unlink()
        with self.assertRaises(store.IndexFormatError):
            stage_replay(original, expected_build=original)
        with self.assertRaises(lifecycle.SourceRevokedError):
            retrieve.open_index()

    def test_base_only_sidecar_cannot_downgrade_protected_integrity(self):
        from basilisk.snapshots import checkpoint

        original = index.build_index(self.book("srd51", 4))
        checkpoint(expected_build=original)
        before = self.s.meta_path.read_bytes()
        catalog = self.s.index_dir / "manifests" / (original + ".json")
        catalog.write_bytes(before)
        chunks = store.build_dir(self.s.index_dir, original) / store.CHUNKS_FILE
        chunks.write_bytes(chunks.read_bytes().replace(b"grapple", b"altered"))
        store.clear_cache()
        with self.assertRaises(store.IndexFormatError):
            retrieve.open_index()
        self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_protected_rebuild_cannot_publish_without_ledger(self):
        from basilisk import lifecycle
        from basilisk.snapshots import checkpoint

        original = index.build_index(self.book("srd51", 4))
        checkpoint(expected_build=original)
        before = self.s.meta_path.read_bytes()
        (self.s.index_dir / "source-access.json").unlink()
        with self.assertRaises(lifecycle.SourceRevokedError):
            index.build_index(self.book("phb", 3))
        self.assertEqual(self.s.meta_path.read_bytes(), before)

    def test_build_path_escape_is_rejected(self):
        from basilisk.snapshots import activate_checkpoint

        original = index.build_index(self.book("srd51"))
        for target in ("../outside", "/tmp/outside", "..", "a/b"):
            with self.subTest(target=target), self.assertRaises(store.IndexFormatError):
                activate_checkpoint(target, expected_build=original)
