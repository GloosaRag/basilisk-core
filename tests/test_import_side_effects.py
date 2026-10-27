"""Importing the core must not change the host process.

Guards audit CORE-02: library modules used to call load_dotenv() and set
HF_HUB_OFFLINE at import, so a server importing basilisk silently inherited
the core repo's .env keys (and paid API access) and a process-wide HF flag.
Runs in a subprocess so module import is real, not cached by other tests.
"""

import os
import subprocess
import sys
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


class ImportSideEffectsTest(unittest.TestCase):
    def test_import_loads_no_dotenv_and_sets_no_hf_flag(self):
        env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
        out = subprocess.run(
            [sys.executable, "-c", PROBE, str(ROOT / "src")],
            capture_output=True, text=True, env=env, timeout=120, check=True)
        self.assertEqual(out.stdout.split(), ["0", "<unset>"])


if __name__ == "__main__":
    unittest.main()
