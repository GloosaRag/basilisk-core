"""Settings: absolute paths, env parsing, scoped override.

Guards audit CORE-45: the core must find its index regardless of the
process cwd, and importing it must not depend on where it was started.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import retrieve, settings
from basilisk.decisions import cli_sink
from basilisk.settings import DEFAULT_EMBEDDING_MODEL, Settings


class FromEnvTest(unittest.TestCase):
    def test_defaults_anchor_data_at_cwd_and_are_absolute(self):
        s = Settings.from_env(env={}, cwd=Path("/srv/app"))
        self.assertEqual(s.data_dir, Path("/srv/app/data").resolve())
        self.assertTrue(s.chroma_dir.is_absolute())
        self.assertEqual(s.meta_path, s.data_dir / "index" / "meta.json")
        self.assertEqual(s.embedding_model, DEFAULT_EMBEDDING_MODEL)
        self.assertTrue(s.decision_log)
        self.assertTrue(s.hf_offline)

    def test_env_overrides(self):
        s = Settings.from_env(env={"BASILISK_DATA_DIR": "/var/basilisk",
                                   "BASILISK_EMBEDDING_MODEL": "m/x",
                                   "BASILISK_DECISION_LOG": "off",
                                   "BASILISK_HF_OFFLINE": "0"},
                              cwd=Path("/srv/app"))
        self.assertEqual(s.data_dir, Path("/var/basilisk").resolve())
        self.assertEqual(s.embedding_model, "m/x")
        self.assertFalse(s.decision_log)
        self.assertFalse(s.hf_offline)

    def test_two_settings_are_independent_and_frozen(self):
        # P01.M01.S01.T03: building one Settings never changes another, and
        # neither can change after it is built.
        a = Settings.from_env(env={"BASILISK_DATA_DIR": "/a",
                                   "BASILISK_EMBEDDING_MODEL": "m/a"})
        b = Settings.from_env(env={"BASILISK_DATA_DIR": "/b"})
        self.assertEqual((a.data_dir, a.embedding_model),
                         (Path("/a").resolve(), "m/a"))
        self.assertEqual((b.data_dir, b.embedding_model),
                         (Path("/b").resolve(), DEFAULT_EMBEDDING_MODEL))
        with self.assertRaises(AttributeError):
            a.data_dir = Path("/b")

    def test_relative_data_dir_resolves_against_cwd(self):
        s = Settings.from_env(env={"BASILISK_DATA_DIR": "store"},
                              cwd=Path("/srv/app"))
        self.assertEqual(s.data_dir, Path("/srv/app/store").resolve())

    def test_bad_bool_fails_loudly_with_value(self):
        with self.assertRaisesRegex(ValueError, "maybe"):
            Settings.from_env(env={"BASILISK_DECISION_LOG": "maybe"})

    def test_blank_model_rejected(self):
        with self.assertRaises(ValueError):
            Settings(data_dir=Path("/x"), embedding_model="  ")


class OverrideTest(unittest.TestCase):
    def test_override_restores_previous(self):
        before = settings.get_settings()
        other = Settings(data_dir=Path("/tmp/basilisk-other"))
        with settings.override(other):
            self.assertIs(settings.get_settings(), other)
        self.assertIs(settings.get_settings(), before)


class CwdIndependenceTest(unittest.TestCase):
    def test_manifest_found_from_another_cwd(self):
        # Arrange: index manifest under an explicit data dir.
        with tempfile.TemporaryDirectory() as tmp, \
                tempfile.TemporaryDirectory() as elsewhere:
            s = Settings(data_dir=Path(tmp) / "data")
            s.meta_path.parent.mkdir(parents=True)
            s.meta_path.write_text(json.dumps(
                {"books": ["b.jsonl"], "languages": {"b": "en"}}),
                encoding="utf-8")
            old_cwd = os.getcwd()
            os.chdir(elsewhere)
            self.addCleanup(os.chdir, old_cwd)
            # Act: readers resolve through settings, not the cwd.
            with settings.override(s):
                langs = retrieve.load_lang_map()
                books = retrieve._index_books()
                mtime = retrieve._manifest_mtime()
        # Assert
        self.assertEqual(langs, {"b": "en"})
        # Relative entries resolve against the data dir, never the cwd.
        self.assertEqual(books, [str(s.data_dir / "b.jsonl")])
        self.assertIsNotNone(mtime)


class DecisionLogTest(unittest.TestCase):
    # Since TZ C3.4 the library records nothing by itself; the CLI sink
    # carries the Settings.decision_log switch and path.
    def test_log_goes_to_settings_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Settings(data_dir=Path(tmp))
            with settings.override(s):
                cli_sink().record({"k": 1})
            rows = s.decision_log_path.read_text(encoding="utf-8")
        self.assertEqual(json.loads(rows), {"k": 1})

    def test_log_disabled_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Settings(data_dir=Path(tmp), decision_log=False)
            with settings.override(s):
                cli_sink().record({"k": 1})
            self.assertFalse(s.decision_log_path.exists())



class ManifestPathTest(unittest.TestCase):
    """Book paths survive moving the data dir (e.g. a /data volume)."""

    def test_written_relative_inside_data_dir_absolute_outside(self):
        from basilisk.index import manifest_book_path
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            inside = data / "processed" / "b.jsonl"
            outside = Path(tmp) / "elsewhere" / "c.jsonl"
            self.assertEqual(manifest_book_path(inside, data),
                             "processed/b.jsonl")
            self.assertEqual(manifest_book_path(outside, data),
                             str(outside.resolve()))

    def test_resolve_new_legacy_and_absolute_entries(self):
        from basilisk.retrieve import resolve_book_path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            (data / "processed").mkdir(parents=True)
            new = data / "processed" / "b.jsonl"
            new.write_text("{}")
            self.assertEqual(resolve_book_path("processed/b.jsonl", data), new)
            # Legacy manifests: "data/processed/b.jsonl" from the repo root.
            self.assertEqual(
                resolve_book_path("data/processed/b.jsonl", data), new)
            self.assertEqual(resolve_book_path(str(new), data), new)

    def test_moved_data_dir_still_resolves(self):
        from basilisk.index import manifest_book_path
        from basilisk.retrieve import resolve_book_path
        with tempfile.TemporaryDirectory() as a, \
                tempfile.TemporaryDirectory() as b:
            built = Path(a) / "data"
            entry = manifest_book_path(built / "processed" / "x.jsonl", built)
            moved = Path(b) / "volume"
            (moved / "processed").mkdir(parents=True)
            (moved / "processed" / "x.jsonl").write_text("{}")
            self.assertEqual(resolve_book_path(entry, moved),
                             moved / "processed" / "x.jsonl")


if __name__ == "__main__":
    unittest.main()
