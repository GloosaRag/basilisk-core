"""Unit tests for the MarianMT-backed translate module.

Direct Helsinki-NLP models (uk<->ru) with fallback to
the raw query. Heavy deps (transformers models, chromadb, encoder) are
stubbed/mocked. The live MarianMT smoke tests (LiveMarianMTTest) assert real
translation quality; they need the HF models on disk, so they run only when
the models are cached or BASILISK_LIVE_MT=1 forces them (nightly / model CI),
and skip on a clean runner instead of failing for a missing download.
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import index, settings, translate
from basilisk.settings import Settings


def _model_cached(repo: str) -> bool:
    """True when the HF snapshot of `repo` is already on disk."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(repo, "config.json"), str)


LIVE_MT = os.environ.get("BASILISK_LIVE_MT") == "1" or all(
    _model_cached(translate._MARIANMT_MODELS[pair])
    for pair in (("uk", "ru"), ("ru", "uk")))


@unittest.skipUnless(LIVE_MT, "MarianMT models not cached; "
                     "set BASILISK_LIVE_MT=1 to force")
class LiveMarianMTTest(unittest.TestCase):
    def test_uk_ru_direct_model(self):
        # Arrange/Act: the previously broken pair, now direct (no pivot).
        out = translate.translate("Які підкласи у жреця", "uk", "ru")
        # Assert: real game-term translation, not pivot garbage.
        self.assertIsInstance(out, str)
        self.assertNotEqual(out, "Які підкласи у жреця")
        self.assertIn("подкласс", out.lower())

    def test_ru_uk_direct_model(self):
        out = translate.translate("Какие подклассы у жреца", "ru", "uk")
        self.assertIsInstance(out, str)
        self.assertNotEqual(out, "Какие подклассы у жреца")
        self.assertIn("підклас", out.lower())

    def test_uppercase_codes_hit_model(self):
        # Arrange/Act: codes arrive dirty (defensive: public fn normalizes).
        out = translate.translate("Які підкласи у жреця", "UK", "RU")
        # Assert: real translation, not raw fallback.
        self.assertIn("подкласс", out.lower())

    def test_default_translator_translates(self):
        out = translate.create_translator().translate(
            "Які підкласи у жреця", "uk", "ru")
        self.assertIn("подкласс", out.lower())


class TranslateCoreTest(unittest.TestCase):
    def test_same_language_returns_original(self):
        self.assertEqual(
            translate.translate("Які підкласи у жреця", "uk", "uk"),
            "Які підкласи у жреця")

    def test_empty_returns_empty(self):
        self.assertEqual(translate.translate("", "uk", "ru"), "")

    def test_unsupported_pair_falls_back_to_original(self):
        # Arrange: pair with no direct model in _MARIANMT_MODELS.
        # Act/Assert: raw query back, never raises.
        self.assertEqual(translate.translate("test", "de", "ar"), "test")
        self.assertEqual(translate.translate("test", "uk", "de"), "test")

    def test_model_map_covers_all_fanout_directions(self):
        # Arrange/Act: every ordered pair between query/corpus langs.
        # Assert: a direct model exists (same-lang needs none) -- a newly
        # indexed book in uk/ru/en is covered with zero code changes.
        langs = ["uk", "ru", "en"]
        for src in langs:
            for tgt in langs:
                if src == tgt:
                    continue
                self.assertIn((src, tgt), translate._MARIANMT_MODELS,
                              f"no direct model for {src}->{tgt}")

    def test_model_load_failure_falls_back_to_original(self):
        # Arrange: loader stubbed to fail.
        # Act/Assert: raw query back, never raises.
        with patch.object(translate, "_load_marianmt", return_value=None):
            out = translate.translate("Які підкласи у жреця", "uk", "ru")
        self.assertEqual(out, "Які підкласи у жреця")

    def test_injected_backend_is_honored_with_normalized_codes(self):
        # Arrange: recording stub backend.
        calls = []
        stub = lambda text, src, tgt: calls.append((src, tgt)) or "STUBBED"
        # Act: mixed-case codes through the injected backend.
        out = translate.translate("тест", " UK ", "Ru", backend=stub)
        # Assert: stub ran with normalized codes, result returned.
        self.assertEqual(out, "STUBBED")
        self.assertEqual(calls, [("uk", "ru")])

    def test_injected_backend_exception_falls_back(self):
        def boom(text, src, tgt):
            raise RuntimeError("backend down")
        out = translate.translate("тест", "uk", "ru", backend=boom)
        self.assertEqual(out, "тест")


class TranslatorProtocolTest(unittest.TestCase):
    def test_create_translator_satisfies_protocol(self):
        # Arrange: recording backend instead of a real model.
        calls = []
        stub = lambda text, src, tgt: calls.append((text, src, tgt)) or "OK"
        t = translate.create_translator(backend=stub)
        # Act/Assert: protocol method exists and routes to the backend.
        self.assertTrue(callable(getattr(t, "translate", None)))
        self.assertEqual(t.translate("тест", "uk", "ru"), "OK")
        self.assertEqual(calls, [("тест", "uk", "ru")])


class PairsForBookLangTest(unittest.TestCase):
    def test_ru_book_gets_both_directions_per_query_lang(self):
        pairs = index.pairs_for_book_lang("ru")
        self.assertNotIn(("ru", "ru"), pairs)
        for q in ("uk", "en"):
            self.assertIn(("ru", q), pairs)
            self.assertIn((q, "ru"), pairs)

    def test_unknown_book_yields_no_pairs(self):
        self.assertEqual(index.pairs_for_book_lang("unknown"), [])
        self.assertEqual(index.pairs_for_book_lang(""), [])


class EnsureTranslationPacksTest(unittest.TestCase):
    def test_skips_unknown_and_dedupes_pairs(self):
        calls = []
        lang_map = {"a": "en", "b": "en", "c": "unknown"}
        outcomes = index.ensure_translation_packs(
            lang_map, ensure_fn=lambda s, t: calls.append((s, t)) or True)
        self.assertNotIn("unknown", [c for pair in calls for c in pair])
        self.assertEqual(len(calls), len(set(calls)))
        self.assertTrue(all(outcomes.values()))

    def test_one_pair_exception_does_not_stop_others(self):
        def flaky(src, tgt):
            if (src, tgt) == ("ru", "uk"):
                raise RuntimeError("network down")
            return True
        outcomes = index.ensure_translation_packs({"b": "ru"},
                                                  ensure_fn=flaky)
        self.assertFalse(outcomes[("ru", "uk")])
        self.assertTrue(outcomes[("uk", "ru")])

    def test_never_raises_when_ensure_fn_always_raises(self):
        outcomes = index.ensure_translation_packs(
            {"b": "ru"}, ensure_fn=lambda s, t: (_ for _ in ()).throw(
                RuntimeError("offline")))
        self.assertTrue(outcomes)
        self.assertTrue(all(v is False for v in outcomes.values()))


class FakeCollection:
    """Minimal Chroma collection stand-in: add() + count()."""

    def __init__(self):
        self.n = 0

    def add(self, ids, embeddings, documents, metadatas):
        self.n = len(ids)

    def count(self):
        return self.n


class FakeChromadb:
    """Module stand-in exposing PersistentClient (patched into sys.modules)."""

    @staticmethod
    def PersistentClient(path=None):
        client = FakeChromadb
        client._col = FakeCollection()

        class Client:
            def delete_collection(self, name):
                raise ValueError("nothing to drop")

            def get_or_create_collection(self, name, metadata=None):
                return FakeChromadb._col

        return Client()


def write_jsonl(path, n=3, book="handbook2024ru"):
    """Tiny book JSONL in build_index() input format."""
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"text": f"правило номер {i} захват",
                                "system": "dnd-5e", "sourcebook": book,
                                "page": i + 1}) + "\n")


class BuildIndexEnsureTest(unittest.TestCase):
    def test_ensure_block_exception_still_succeeds(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "book.jsonl"
            write_jsonl(jsonl)
            data = Settings(data_dir=Path(tmp) / "data")
            meta = data.meta_path
            encode = (lambda texts: np.ones((len(texts), 4),
                                            dtype=np.float32), None)
            with (patch.object(index, "load_encoder", return_value=encode),
                  patch.object(index, "detect_book_language",
                               return_value="ru"),
                  patch.object(index, "ensure_translation_packs",
                               side_effect=RuntimeError("model boom")),
                  settings.override(data),
                  patch.dict(sys.modules, {"chromadb": FakeChromadb})):
                index.build_index([str(jsonl)])
            manifest = json.loads(meta.read_text(encoding="utf-8"))
            self.assertEqual(manifest["count"], 3)
            self.assertEqual(manifest["languages"],
                             {"handbook2024ru": "ru"})


if __name__ == "__main__":
    unittest.main()
