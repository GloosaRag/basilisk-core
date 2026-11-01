"""Importing the core must not change the host process.

Guards audit CORE-02: library modules used to call load_dotenv() and set
HF_HUB_OFFLINE at import, so a server importing basilisk silently inherited
the core repo's .env keys (and paid API access) and a process-wide HF flag.
Runs in a subprocess so module import is real, not cached by other tests.

Also guards the optional ``ocr`` extra: a plain install must never pull
rapidocr/onnxruntime/cv2/numpy through the import path.
"""

import os
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROBE = """
import os, sys
import dotenv
calls = []
dotenv.load_dotenv = lambda *a, **k: calls.append(1) or False
sys.path.insert(0, sys.argv[1])
import basilisk.decide, basilisk.index, basilisk.llm, basilisk.pipeline
import basilisk.retrieve, basilisk.translate
print(len(calls), os.environ.get("HF_HUB_OFFLINE", "<unset>"))
"""


OCR_PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
__import__(sys.argv[2])
print(" ".join(m for m in ("rapidocr", "onnxruntime", "cv2", "numpy")
               if m in sys.modules))
"""

OCR_MODULES = ("rapidocr", "onnxruntime", "cv2")
# A plain core install already needs numpy for the retrieval pipeline, so
# ingest/api may import it; the OCR modules themselves must not.
OCR_ONLY_MODULES = ("basilisk.ocr", "basilisk.ocr_sandbox")
CORE_MODULES = ("basilisk.ingest", "basilisk.api")

OCR_PINS = ["rapidocr==3.10.0", "onnxruntime==1.31.1",
            "opencv-python-headless==4.11.0.86", "numpy<2"]


def _package_name(spec: str) -> str:
    """Distribution name of a PEP 508 requirement string. Pure."""
    return spec.split("==")[0].split("<")[0].split(">")[0].strip()


class ImportSideEffectsTest(unittest.TestCase):
    def test_import_loads_no_dotenv_and_sets_no_hf_flag(self):
        env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
        out = subprocess.run(
            [sys.executable, "-c", PROBE, str(ROOT / "src")],
            capture_output=True, text=True, env=env, timeout=120, check=True)
        self.assertEqual(out.stdout.split(), ["0", "<unset>"])

    def _imported(self, module: str) -> set[str]:
        out = subprocess.run(
            [sys.executable, "-c", OCR_PROBE, str(ROOT / "src"), module],
            capture_output=True, text=True, timeout=120, check=True)
        return set(out.stdout.split())

    def test_ocr_extra_pins(self):
        with (ROOT / "pyproject.toml").open("rb") as fh:
            pyproject = tomllib.load(fh)
        pins = pyproject["project"]["optional-dependencies"]["ocr"]
        self.assertEqual(pins, OCR_PINS)
        names = {_package_name(spec) for spec in pins}
        self.assertNotIn("opencv-python", names)

    def test_importing_core_never_imports_the_ocr_stack(self):
        for module in (*CORE_MODULES, *OCR_ONLY_MODULES):
            with self.subTest(module=module):
                imported = self._imported(module)
                self.assertEqual(imported & set(OCR_MODULES), set(),
                                 f"{module} imported {sorted(imported)}")

    def test_ocr_modules_do_not_import_numpy(self):
        for module in OCR_ONLY_MODULES:
            with self.subTest(module=module):
                self.assertNotIn("numpy", self._imported(module))


if __name__ == "__main__":
    unittest.main()
