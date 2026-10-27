"""Translation outcome status (TZ C7.1, audit CORE-32).

translate() falls back to the raw text, which looks exactly like success;
translate_result() says what happened, and pre-warm relies on it. No real
models: the loader and backend are faked.
"""

import unittest
from unittest.mock import patch

from basilisk import index, translate
from basilisk.translate import translate_result


class StatusTest(unittest.TestCase):
    def test_nothing_to_do_is_unchanged(self):
        for args in (("", "uk", "ru"), ("x", "uk", "uk"), ("x", "", "ru")):
            self.assertEqual(translate_result(*args).status, "unchanged")

    def test_unsupported_pair(self):
        r = translate_result("x", "uk", "de")
        self.assertEqual((r.text, r.status), ("x", "unsupported_pair"))

    def test_missing_model_is_reported_not_disguised(self):
        with patch.object(translate, "_load_marianmt", return_value=None):
            r = translate_result("Які підкласи", "uk", "ru")
        self.assertEqual((r.text, r.status), ("Які підкласи", "model_unavailable"))
        self.assertFalse(r.translated)

    def test_backend_outcomes(self):
        ok = translate_result("x", "uk", "ru", backend=lambda t, s, d: "y")
        self.assertEqual((ok.text, ok.status), ("y", "translated"))
        empty = translate_result("x", "uk", "ru", backend=lambda t, s, d: "")
        self.assertEqual((empty.text, empty.status), ("x", "failed"))

        def boom(t, s, d):
            raise RuntimeError("down")

        self.assertEqual(translate_result("x", "uk", "ru", backend=boom).status,
                         "failed")

    def test_translate_keeps_returning_text(self):
        self.assertEqual(translate.translate("x", "uk", "ru",
                                             backend=lambda t, s, d: "y"), "y")


class PrewarmStatusTest(unittest.TestCase):
    def test_missing_models_are_reported_missing(self):
        # Regression: pre-warm checked bool(translate("test")), which is
        # True for the raw-text fallback, so every pair looked ready.
        with patch.object(translate, "_load_marianmt", return_value=None):
            outcomes = index.ensure_translation_packs({"b": "ru"})
        self.assertTrue(outcomes)
        self.assertFalse(any(outcomes.values()), outcomes)


if __name__ == "__main__":
    unittest.main()


class OfflineLoadTest(unittest.TestCase):
    """Offline loads use the cached snapshot directory, never the hub id:
    transformers starts a hub-calling auto-conversion for hub ids even
    with local_files_only=True."""

    def setUp(self):
        translate._marianmt_cache.clear()
        self.addCleanup(translate._marianmt_cache.clear)

    def fake_transformers(self, seen):
        import sys
        import types

        def from_pretrained(source, local_files_only):
            seen.append((source, local_files_only))
            return object()

        cls = type("Fake", (), {"from_pretrained": staticmethod(from_pretrained)})
        mod = types.ModuleType("transformers")
        mod.MarianMTModel = mod.MarianTokenizer = cls
        return patch.dict(sys.modules, {"transformers": mod})

    def test_offline_loads_from_the_snapshot_path(self):
        seen = []
        with self.fake_transformers(seen), \
                patch("huggingface_hub.snapshot_download",
                      return_value="/cache/opus-mt-uk-ru") as snap:
            self.assertIsNotNone(translate._load_marianmt("uk", "ru"))
        snap.assert_called_once_with("Helsinki-NLP/opus-mt-uk-ru", local_files_only=True)
        self.assertEqual(seen, [("/cache/opus-mt-uk-ru", True)] * 2)

    def test_uncached_model_is_unavailable_offline(self):
        seen = []
        with self.fake_transformers(seen), \
                patch("huggingface_hub.snapshot_download",
                      side_effect=OSError("not in cache")):
            r = translate_result("тест", "uk", "ru")
        self.assertEqual(r.status, "model_unavailable")
        self.assertEqual(seen, [])
