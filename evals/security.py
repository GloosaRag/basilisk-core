#!/usr/bin/env python3
"""Deterministic access-safety gate: composes the security unit suites.

The core already guards tension boundaries in focused tests (cross-notebook
scope, source revocation/deletion, evidence filters, scan/table handling,
conflicting evidence). This gate runs those suites as one class so a
regression gate can report access safety separately from retrieval and
answer quality. It adds no duplicate fixtures and makes no provider call.

A group passes only when every test module in it passes; 100% is the
threshold because each case asserts a concrete no-leak/deny invariant.

Run: uv run python evals/security.py [--only GROUP] [--report out.json]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {
    "acl_scope": [
        "tests.test_notebook_isolation",
        "tests.test_public_corpora",
        "tests.test_context",
        "tests.test_engine_scope",
    ],
    "source_lifecycle": ["tests.test_source_lifecycle"],
    "evidence_filters": [
        "tests.test_evidence_filters",
        "tests.test_context_budget",
    ],
    "scans_tables": [
        "tests.test_ingest_ocr",
        "tests.test_document_parsers",
        "tests.test_documents_api",
    ],
    "conflicts": [
        "tests.test_conflicting_evidence",
        "tests.test_ruleset_comparison",
    ],
    "prompt_injection": [
        "tests.test_screening",
        "tests.test_grounding_policy",
    ],
}


def group_ok(returncode: int, output: str) -> bool:
    """A group passes only with real tests and no skips. Pure.

    unittest exits 0 for an empty module or an all-skipped one; neither is
    evidence that an access invariant was exercised.
    """
    if returncode != 0:
        return False
    match = re.search(r"Ran (\d+) tests?", output)
    if match is None or int(match.group(1)) == 0:
        return False
    return re.search(r"skipped=\d+", output) is None


def run_group(name: str, modules: list[str]) -> dict:
    """One unittest subprocess. No network, no models, no provider."""
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", *modules, "-q"],
        cwd=ROOT, capture_output=True, text=True,
    )
    output = proc.stdout + proc.stderr
    match = re.search(r"Ran (\d+) tests?", output)
    return {
        "name": name,
        "modules": modules,
        "pass": group_ok(proc.returncode, output),
        "returncode": proc.returncode,
        "tests": int(match.group(1)) if match else 0,
        "skipped": "skipped=" in output,
        "output": output[-4000:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Access-safety gate.")
    parser.add_argument("--only", choices=sorted(GROUPS), default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    groups = [run_group(name, modules) for name, modules in GROUPS.items()
              if args.only is None or name == args.only]
    passed = sum(1 for group in groups if group["pass"])
    ok = bool(groups) and passed == len(groups)
    for group in groups:
        status = "PASS" if group["pass"] else "FAIL"
        print(f"{group['name']:18s} {status} ({len(group['modules'])} modules)")
    print(f"access safety: {passed}/{len(groups)} groups | "
          f"{'PASS' if ok else 'FAIL'}")
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"groups": groups, "pass": ok},
                                  ensure_ascii=False, indent=1),
                       encoding="utf-8")
    if not ok:
        for group in groups:
            if not group["pass"]:
                print(f"\n{group['name']} output:\n{group['output']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
