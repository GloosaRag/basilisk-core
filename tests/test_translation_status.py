"""Translation outcome status (TZ C7.1, audit CORE-32).

translate() falls back to the raw text, which looks exactly like success;
translate_result() says what happened, and pre-warm relies on it. No real
models: the loader and backend are faked.
"""

import unittest
from unittest.mock import patch

from ragout import index, translate
from ragout.translate import translate_result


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
