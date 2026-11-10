#!/usr/bin/env python3
"""Separate-class regression gate: retrieval, answer, access safety.

One failed critical class is never hidden by an aggregate: each class gets
its own verdict, then the gate exits 1 when any critical class fails.
Answer support (L2) is deliberately not a gate until P03.M04.S01.T03;
`NOT RUN` is reported instead of a fake PASS.

`--allow-red CLASS` keeps a known-red class visible without blocking (used
for the answer class until the recorded answers improve). Retrieval and
access safety are never allowed red by the committed workflow.

Run against the intended corpus:
  BASILISK_DATA_DIR=... uv run python evals/gate.py [--allow-red CLASS]

Thresholds:
  retrieval    0 REGRESSION vs evals/baseline.json; a missing baseline is
               a failure, not a silent green
  answer       complete fixture for every non-garbage entry; citations
               >=95% broad and 100% on at least 5 acceptance entries;
               honest refusals 100%; no unexpected refusal
  access       100% of security groups pass (each asserts a deny/no-leak
               and must run at least one non-skipped test)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "evals" / "golden_qa.json"
CITATION_MIN = 0.95
ACCEPTANCE_MIN = 1.0
ACCEPTANCE_MIN_ENTRIES = 5
REFUSAL_MIN = 1.0
CRITICAL = ("retrieval/scoped", "retrieval/all", "answer/structural",
            "access/safety")
ALLOWED_RED = {"answer/structural"}
EXPECTED_SECURITY_GROUPS = {
    "acl_scope", "source_lifecycle", "evidence_filters",
    "scans_tables", "conflicts", "prompt_injection",
}
SKIP_TYPES = {"garbage"}


def run_child(argv: list[str], report: Path) -> tuple[subprocess.CompletedProcess, dict | None]:
    """Run one gate child; a missing/invalid report is a class failure."""
    proc = subprocess.run(
        [sys.executable, *argv, "--report", str(report)],
        cwd=ROOT, capture_output=True, text=True, env=os.environ.copy(),
    )
    try:
        data = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    return proc, data


def retrieval_class(returncode: int, report: dict | None) -> tuple[bool, dict]:
    """A retrieval class passes only on a real baseline comparison. Pure."""
    if returncode != 0:
        return False, {"exit": returncode,
                       "reason": "regression, error or corpus mismatch"}
    if not report or not report.get("entries"):
        return False, {"reason": "no retrieval report"}
    baseline = report.get("baseline") or {}
    if not baseline.get("present") or not baseline.get("entries"):
        return False, {"reason": "no baseline compared"}
    if not baseline.get("fingerprint"):
        return False, {"reason": "baseline has no index fingerprint"}
    compared = baseline.get("compared", 0)
    new = baseline.get("new", 0)
    skipped = sum(1 for row in report["entries"]
                  if row.get("verdict") == "SKIP")
    if compared <= 0:
        return False, {"reason": "no entry was compared to the baseline"}
    if new > 0:
        return False, {"reason": f"{new} entry(ies) have no baseline"}
    if compared + new + skipped != baseline["entries"]:
        return False, {"reason": "baseline coverage changed",
                       "compared": compared, "new": new,
                       "skipped": skipped,
                       "baseline_entries": baseline["entries"]}
    return True, {"entries": len(report["entries"]),
                  "baseline_entries": baseline["entries"],
                  "compared": compared, "skipped": skipped,
                  "fingerprint": baseline.get("fingerprint")}


def answer_class(report: dict | None, golden_ids: set[str],
                 returncode: int) -> tuple[bool, dict]:
    """Structural answer verdict from the answer report. Pure."""
    if not report or "summary" not in report:
        return False, {"exit": returncode, "reason": "no answer report"}
    summary = report["summary"]
    rows = report.get("entries", [])
    reported = {row.get("id") for row in rows}
    missing = sorted(golden_ids - reported)
    acceptance = [row["checks"]["citations_ok"]
                  for row in rows
                  if row.get("acceptance") and row.get("checks")
                  and row["checks"].get("refusal_ok") is not True
                  and row["checks"].get("unexpected_refusal") is not True
                  and row["checks"].get("citations_ok") is not None]
    acceptance_rate = (round(sum(acceptance) / len(acceptance), 3)
                       if acceptance else None)
    unexpected = summary.get("unexpected_refusals")
    unexpected_count = summary.get("unexpected_refusal_count")
    refusal_failures = summary.get("refusal_citation_failures")
    honest_refusal_failures = summary.get("refusal_failures")
    ok = (
        returncode == 0
        and bool(summary.get("complete"))
        and summary.get("stale", 0) == 0
        and summary.get("uncached", 0) == 0
        and not missing
        and unexpected_count == 0
        and refusal_failures == 0
        and honest_refusal_failures == 0
        and (summary.get("citation_validity") is None
             or summary["citation_validity"] >= CITATION_MIN)
        and len(acceptance) >= ACCEPTANCE_MIN_ENTRIES
        and acceptance_rate is not None
        and acceptance_rate >= ACCEPTANCE_MIN
    )
    return ok, {
        "exit": returncode,
        "citation_validity": summary.get("citation_validity"),
        "acceptance_citation_validity": acceptance_rate,
        "acceptance_entries": len(acceptance),
        "honest_refusals": summary.get("honest_refusals"),
        "refusal_failures": honest_refusal_failures,
        "refusal_citations": summary.get("refusal_citations"),
        "unexpected_refusals": unexpected,
        "unexpected_refusal_count": unexpected_count,
        "refusal_citation_failures": refusal_failures,
        "missing": missing,
        "complete": bool(summary.get("complete")),
    }


def structural_ok(checks: dict | None) -> bool:
    """An answer entry is structurally sound only if every hard check holds."""
    if not checks:
        return False
    if checks.get("unexpected_refusal") is True:
        return False
    return not any(checks.get(name) is False for name in
                   ("citations_ok", "refusal_ok"))


def matrix(golden: list[dict], retrieval: dict | None,
           answer: dict | None) -> dict[str, dict[str, dict]]:
    """Counts by edition, class and language. Pure."""
    by_id = {entry["id"]: entry for entry in golden}
    r = {row["id"]: row for row in (retrieval or {}).get("entries", [])}
    a = {row["id"]: row for row in (answer or {}).get("entries", [])}
    tables: dict[str, dict[str, dict]] = {}
    for key in ("edition", "class", "lang"):
        groups: dict[str, dict] = defaultdict(
            lambda: {"n": 0, "retrieval_pass": 0, "retrieval_fail": 0,
                     "retrieval_skip": 0, "answer_pass": 0, "answer_fail": 0})
        for entry_id, entry in by_id.items():
            name = entry.get(key) or "unknown"
            group = groups[name]
            group["n"] += 1
            verdict = (r.get(entry_id) or {}).get("verdict")
            if verdict == "PASS":
                group["retrieval_pass"] += 1
            elif verdict in ("FAIL", "ERROR"):
                group["retrieval_fail"] += 1
            elif verdict == "SKIP":
                group["retrieval_skip"] += 1
            if entry_id in a:
                if structural_ok(a[entry_id].get("checks")):
                    group["answer_pass"] += 1
                else:
                    group["answer_fail"] += 1
        tables[key] = dict(sorted(groups.items()))
    return tables


def print_matrix(table: dict[str, dict[str, dict]]) -> None:
    for key, groups in table.items():
        print(f"\nmatrix by {key}")
        print(f"{key:12s} {'n':>3} {'retr+':>6} {'retr-':>6} "
              f"{'skip':>5} {'ans+':>5} {'ans-':>5}")
        for name, g in groups.items():
            print(f"{name:12s} {g['n']:3d} {g['retrieval_pass']:6d} "
                  f"{g['retrieval_fail']:6d} {g['retrieval_skip']:5d} "
                  f"{g['answer_pass']:5d} {g['answer_fail']:5d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate-class eval gate.")
    parser.add_argument("--report", default=None)
    parser.add_argument("--allow-red", default="",
                        help="comma-separated critical classes that may fail "
                             "without failing the gate")
    args = parser.parse_args()
    allowed = {name.strip() for name in args.allow_red.split(",") if name.strip()}

    golden = json.loads(DATASET.read_text(encoding="utf-8"))
    golden_ids = {entry["id"] for entry in golden
                  if entry.get("type") not in SKIP_TYPES}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scoped_proc, scoped = run_child(
            [str(ROOT / "evals" / "run.py"), "--quiet"],
            tmp_path / "retrieval-scoped.json")
        all_proc, all_ret = run_child(
            [str(ROOT / "evals" / "run.py"), "--quiet", "--scope", "all"],
            tmp_path / "retrieval-all.json")
        answer_proc, answer = run_child(
            [str(ROOT / "evals" / "answers.py"), "--quiet"],
            tmp_path / "answer.json")
        security_proc, security = run_child(
            [str(ROOT / "evals" / "security.py")],
            tmp_path / "security.json")

    answer_ok, answer_details = answer_class(answer, golden_ids,
                                              answer_proc.returncode)
    security_names = {group.get("name") for group in
                      (security or {}).get("groups", [])}
    missing_groups = sorted(EXPECTED_SECURITY_GROUPS - security_names)
    security_ok = (security_proc.returncode == 0
                   and bool((security or {}).get("pass"))
                   and not missing_groups)
    classes = [
        ("retrieval/scoped", *retrieval_class(scoped_proc.returncode, scoped)),
        ("retrieval/all", *retrieval_class(all_proc.returncode, all_ret)),
        ("answer/structural", answer_ok, answer_details),
        ("answer/support", None, {"reason": "L2 report-only: calibration gate not met (T03)"}),
        ("access/safety", security_ok,
         {"exit": security_proc.returncode,
          "groups": sorted(security_names),
          "missing_groups": missing_groups}),
    ]
    known = {name for name, _, _ in classes}
    if allowed - known:
        parser.error(f"unknown --allow-red class: {', '.join(sorted(allowed - known))}")
    if allowed - ALLOWED_RED:
        parser.error("only answer/structural may be allowed red")

    print("class               verdict  details")
    failed = []
    for name, ok, details in classes:
        verdict = "NOT RUN" if ok is None else ("PASS" if ok else "FAIL")
        print(f"{name:19s} {verdict:7s}  {json.dumps(details, ensure_ascii=False)}")
        if ok is False and name in CRITICAL:
            failed.append(name)

    table = matrix(golden, scoped, answer)
    print_matrix(table)
    blocking = [name for name in failed if name not in allowed]
    if not failed:
        verdict = "PASS"
    elif blocking:
        verdict = f"FAIL ({', '.join(failed)})"
    else:
        verdict = f"PASS (allowed red: {', '.join(failed)})"
    print(f"\noverall: {verdict}")
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "classes": [{"name": name, "pass": ok, "details": details}
                        for name, ok, details in classes],
            "matrix": table, "allow_red": sorted(allowed),
            "overall": not blocking,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    if blocking:
        for name, proc in (("retrieval/scoped", scoped_proc),
                           ("retrieval/all", all_proc),
                           ("answer/structural", answer_proc),
                           ("access/safety", security_proc)):
            if name in blocking:
                print(f"\n{name} output:\n{proc.stdout[-4000:]}{proc.stderr[-2000:]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
