"""Public facade and examples smoke (P03.M04.S02.T02)."""

import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [ROOT / "examples" / "search_smoke.py",
            ROOT / "examples" / "ask_smoke.py"]


REQUIRED_EXPORTS = {
    "AccessRequest", "CrossEncoderReranker", "HistoryTurn", "MAX_K",
    "OcrBudgetError", "PlanRequest", "ProviderAttempt",
    "SourceSummaryRequest", "SourceSummaryResult", "resolve_authority",
}


class PublicFacadeTest(unittest.TestCase):
    def test_every_export_exists_and_all_has_no_duplicates(self):
        import basilisk.api as api
        self.assertEqual(len(api.__all__), len(set(api.__all__)))
        self.assertTrue(set(api.__all__) >= REQUIRED_EXPORTS)
        for name in api.__all__:
            self.assertTrue(hasattr(api, name), name)


class ExampleSmokeTest(unittest.TestCase):
    def test_examples_run_without_index_models_or_secrets(self):
        for path in EXAMPLES:
            with self.subTest(path=path.name), tempfile.TemporaryDirectory() as tmp:
                env = {
                    **os.environ,
                    "BASILISK_DATA_DIR": tmp,
                    "BASILISK_HF_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "GEMINI_API_KEY": "",
                    "GROQ_API_KEY": "",
                    "TYPESAFE_API_KEY": "",
                }
                run = subprocess.run(
                    [sys.executable, str(path)], cwd=ROOT, env=env,
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(run.returncode, 0, run.stderr[-2000:])
                self.assertIn("srd51", run.stdout)

    def test_examples_import_only_the_public_facade(self):
        for path in EXAMPLES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (isinstance(node, ast.ImportFrom) and node.module
                        and node.module.startswith("basilisk")):
                    self.assertEqual(node.module, "basilisk.api", path.name)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("basilisk."),
                                         f"{path.name}: {alias.name}")


if __name__ == "__main__":
    unittest.main()
