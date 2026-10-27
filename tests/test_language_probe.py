"""Warm-up reports a broken language detector (C9.5 follow-up).

detect_language() never raises, so a detector that cannot load looked
like "unknown language" on every query and silently switched the
translation fan-out off (seen: a venv upgraded in place lost the
`fasttext` module). warmup() now probes it. No models.
"""

import unittest
from unittest import mock

from basilisk import index, language, retrieve
from basilisk.api import RagEngine


def broken(text):
    raise ModuleNotFoundError("No module named 'fasttext'")


class ProbeTest(unittest.TestCase):
    def test_probe_raises_on_a_broken_or_empty_detector(self):
        with self.assertRaises(ModuleNotFoundError):
            language.probe(broken)
        with self.assertRaises(RuntimeError):
            language.probe(lambda t: ("", 0.0))
        language.probe(lambda t: ("uk", 0.99))  # healthy: no error

    def test_warmup_reports_language_false_without_raising(self):
        status = RagEngine().status().model_copy(update={"index_ready": False})
        with mock.patch.object(RagEngine, "status", return_value=status), \
                mock.patch.object(index, "load_encoder"), \
                mock.patch.object(language, "_fast_langdetect", broken), \
                self.assertLogs("basilisk.api", "WARNING") as logs:
            report = RagEngine().warmup()
        self.assertFalse(report.language)
        self.assertIn("language failed (ModuleNotFoundError)", "".join(logs.output))

    def test_warmup_reports_language_true_when_it_works(self):
        status = RagEngine().status().model_copy(update={"index_ready": False})
        with mock.patch.object(RagEngine, "status", return_value=status), \
                mock.patch.object(index, "load_encoder"), \
                mock.patch.object(retrieve, "load_lang_map", return_value={}), \
                mock.patch.object(language, "_fast_langdetect",
                                  lambda t: ("uk", 0.99)):
            self.assertTrue(RagEngine().warmup().language)


if __name__ == "__main__":
    unittest.main()
