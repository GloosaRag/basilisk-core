#!/usr/bin/env python3
"""L2 judge calibration (P03.M04.S01.T03): agreement with labels.

The judge is the existing claim verifier (`basilisk.verification`), not a
new prompt. This script replays a labelled sample: one claim + the exact
carried passages, one provider call per claim, then reports agreement,
a confusion matrix, per-class precision/recall and every error.

L2 stays report-only unless the sample is human-reviewed and agreement is
at least THRESHOLD. It never replaces the deterministic gates.

Labels live in `evals/fixtures/judge_labels.json`; a draft label set is
marked `human_reviewed: false` and cannot enable L2.

Run (paid):
  uv run python evals/judge_calibration.py --provider gemini --delay 5 \
    --report docs/reports/l2-calibration.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

LABELS = PROJECT_ROOT / "evals" / "fixtures" / "judge_labels.json"
BASELINE = PROJECT_ROOT / "evals" / "answer_baseline.json"
THRESHOLD = 0.85
MIN_LABELS = 50
MIN_PER_CLASS = 5
MIN_KAPPA = 0.6
MIN_MACRO_RECALL = 0.75
MIN_CLASS_RECALL = 0.5
MAJORITY_MARGIN = 0.10
CLASSES = ("supported", "unsupported", "ambiguous")
STATUS_LABEL = {
    "supported": "supported",
    "contradicted": "unsupported",
    "insufficient": "ambiguous",
}


def map_status(status: str) -> str:
    """Judge status -> human label; anything else is an error. Pure."""
    return STATUS_LABEL.get(status, "error")


def combine(statuses: list[str]) -> str:
    """One label for a multi-sentence claim. Pure and fail-closed."""
    if not statuses:
        return "error"
    labels = {map_status(status) for status in statuses}
    if "error" in labels:
        return "error"
    if labels == {"supported"}:
        return "supported"
    if "unsupported" in labels:
        return "unsupported"
    return "ambiguous"


def agreement(rows: list[dict]) -> float | None:
    """Fraction of valid predictions that equal the human label. Pure."""
    valid = [row for row in rows if row["predicted"] in CLASSES]
    if not valid:
        return None
    return sum(row["predicted"] == row["label"] for row in valid) / len(valid)


def confusion(rows: list[dict]) -> dict[str, dict[str, int]]:
    """label -> predicted -> count, including an error bucket. Pure."""
    table = {label: {name: 0 for name in (*CLASSES, "error")}
             for label in CLASSES}
    for row in rows:
        actual = row["label"]
        predicted = row["predicted"]
        table.setdefault(actual, {name: 0 for name in (*CLASSES, "error")})
        table[actual][predicted] = table[actual].get(predicted, 0) + 1
    return table


def per_class(rows: list[dict]) -> dict[str, dict]:
    """Precision/recall per label over valid predictions. Pure."""
    valid = [row for row in rows if row["predicted"] in CLASSES]
    out = {}
    for label in CLASSES:
        tp = sum(1 for row in valid
                 if row["label"] == label and row["predicted"] == label)
        predicted = sum(1 for row in valid if row["predicted"] == label)
        actual = sum(1 for row in valid if row["label"] == label)
        out[label] = {
            "n": actual,
            "precision": round(tp / predicted, 3) if predicted else None,
            "recall": round(tp / actual, 3) if actual else None,
        }
    return out


def kappa(rows: list[dict]) -> float | None:
    """Cohen's kappa over the three labels. Pure; None when undefined."""
    valid = [row for row in rows if row["predicted"] in CLASSES]
    if not valid:
        return None
    observed = sum(row["predicted"] == row["label"] for row in valid) / len(valid)
    actual = Counter(row["label"] for row in valid)
    predicted = Counter(row["predicted"] for row in valid)
    expected = sum(actual[label] * predicted[label] for label in CLASSES) / (
        len(valid) ** 2)
    if math.isclose(expected, 1.0):
        return None
    return round((observed - expected) / (1 - expected), 3)


def _majority(counts: dict[str, int], n: int) -> float:
    return (max(counts.values(), default=0) / n) if n else 0.0


def _macro_recall(recalls: dict[str, float | None]) -> float:
    return sum((recalls.get(name) or 0.0) for name in CLASSES) / len(CLASSES)


def decide(labels: dict, agreement_rate: float | None, coverage: float,
           n: int, counts: dict[str, int], kappa_value: float | None,
           recalls: dict[str, float | None]) -> bool:
    """L2 can be auxiliary only for an adequate, reviewed, calibrated sample."""
    reviewed = (labels.get("status") == "reviewed"
                and labels.get("human_reviewed") is True)
    adequate = (
        (n >= MIN_LABELS
         and all(counts.get(name, 0) >= MIN_PER_CLASS for name in CLASSES))
        or (agreement_rate is not None
            and agreement_rate >= _majority(counts, n) + MAJORITY_MARGIN)
    )
    return bool(
        reviewed
        and coverage == 1.0
        and adequate
        and agreement_rate is not None and agreement_rate >= THRESHOLD
        and kappa_value is not None and kappa_value >= MIN_KAPPA
        and _macro_recall(recalls) >= MIN_MACRO_RECALL
        and (recalls.get("unsupported") or 0.0) >= MIN_CLASS_RECALL
        and (recalls.get("ambiguous") or 0.0) >= MIN_CLASS_RECALL
    )


def _display_path(value: str) -> str:
    """Repo-relative when possible; absolute otherwise. Pure."""
    path = Path(value).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def load_rows(labels: dict, baseline: dict, passages: dict) -> list[dict]:
    """Validate labels against the recorded fixture. Pure given inputs."""
    from basilisk.verification import segments as split_segments

    base = baseline["entries"]
    rows = []
    seen_ids: set[str] = set()
    seen_segments: set[tuple[str, int]] = set()
    seen_claims: set[str] = set()
    for item in labels["labels"]:
        if item.get("id") in seen_ids:
            raise ValueError(f"duplicate label id {item.get('id')!r}")
        seen_ids.add(item.get("id"))
        segment_key = (item.get("entry_id"), item.get("segment_index"))
        if segment_key in seen_segments:
            raise ValueError(f"duplicate label segment {segment_key!r}")
        seen_segments.add(segment_key)
        if item.get("claim_sha256") in seen_claims:
            raise ValueError("duplicate claim text in labels")
        seen_claims.add(item.get("claim_sha256"))
        entry = base.get(item["entry_id"])
        if entry is None:
            raise ValueError(f"label {item['id']}: unknown entry")
        digest = hashlib.sha256(item["claim"].encode()).hexdigest()
        if digest != item.get("claim_sha256"):
            raise ValueError(f"label {item['id']}: claim text changed")
        if item.get("label") not in CLASSES:
            raise ValueError(f"label {item['id']}: unknown label")
        if entry.get("source") == "local-refusal":
            raise ValueError(f"label {item['id']}: refusal has no claim")
        answer_segments = split_segments(entry["answer"])
        index = item.get("segment_index")
        if type(index) is not int or not 0 <= index < len(answer_segments):
            raise ValueError(f"label {item['id']}: segment_index out of range")
        if answer_segments[index].text != item["claim"]:
            raise ValueError(f"label {item['id']}: claim is not that segment")
        if entry.get("prompt_sha256") != item.get("entry_prompt_sha256"):
            raise ValueError(f"label {item['id']}: recorded prompt changed")
        used_ids = entry.get("used_ids", [])
        try:
            used = [passages[chunk_id] for chunk_id in used_ids]
        except KeyError as exc:
            raise ValueError(f"label {item['id']}: missing chunk {exc.args[0]}") from None
        expected_used = hashlib.sha256(json.dumps(
            [(chunk_id, passages[chunk_id]["text"]) for chunk_id in used_ids],
            ensure_ascii=False).encode()).hexdigest()
        if item.get("used_sha256") != expected_used:
            raise ValueError(f"label {item['id']}: carried evidence changed")
        rows.append({"item": item, "used": used,
                     "label": item["label"]})
    return rows


def _decision(labels: dict, enabled: bool, coverage: float, n: int,
              counts: dict[str, int], kappa_value: float | None,
              agreement_rate: float | None,
              recalls: dict[str, float | None]) -> str:
    """Human-readable reason(s) for the L2 decision. Pure."""
    if enabled:
        return "enabled as an auxiliary metric"
    reasons = []
    reviewed = (labels.get("status") == "reviewed"
                and labels.get("human_reviewed") is True)
    if not reviewed:
        reasons.append("labels are not reviewed")
    if coverage < 1.0:
        reasons.append(f"coverage {coverage:.3f} < 1.0")
    adequate = (
        (n >= MIN_LABELS
         and all(counts.get(name, 0) >= MIN_PER_CLASS for name in CLASSES))
        or (agreement_rate is not None
            and agreement_rate >= _majority(counts, n) + MAJORITY_MARGIN)
    )
    if not adequate:
        reasons.append(
            f"sample {n} < {MIN_LABELS} labels or a class < {MIN_PER_CLASS}, "
            f"and agreement does not beat majority by {MAJORITY_MARGIN}")
    if agreement_rate is None or agreement_rate < THRESHOLD:
        reasons.append(f"agreement {agreement_rate} < {THRESHOLD}")
    if kappa_value is None or kappa_value < MIN_KAPPA:
        reasons.append(f"kappa {kappa_value} < {MIN_KAPPA}")
    if _macro_recall(recalls) < MIN_MACRO_RECALL:
        reasons.append(f"macro recall {round(_macro_recall(recalls), 3)} < "
                       f"{MIN_MACRO_RECALL}")
    if (recalls.get("unsupported") or 0.0) < MIN_CLASS_RECALL:
        reasons.append("unsupported recall < 0.5")
    if (recalls.get("ambiguous") or 0.0) < MIN_CLASS_RECALL:
        reasons.append("ambiguous recall < 0.5")
    return "report-only: " + "; ".join(reasons)


def main() -> None:
    parser = argparse.ArgumentParser(description="L2 judge calibration.")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "groq"])
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--labels", default=str(LABELS))
    parser.add_argument("--baseline", default=str(BASELINE))
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    if args.delay < 0 or not math.isfinite(args.delay):
        parser.error("--delay must be a finite non-negative number")

    from dotenv import load_dotenv

    from basilisk import llm, settings
    from basilisk.credentials import Credentials
    from basilisk.domain import GroundingPolicy
    from basilisk.retrieve import open_index
    from basilisk.verification import verify

    settings.configure(settings.Settings.from_env(cwd=PROJECT_ROOT))
    load_dotenv(PROJECT_ROOT / ".env")
    provider = llm.make_provider(args.provider, Credentials.from_env(os.environ))
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    passages = {row.id: {"id": row.id, "text": row.text,
                         "metadata": row.metadata}
                for row in open_index().rows}
    rows = load_rows(labels, baseline, passages)

    results = []
    for row in rows:
        item = row["item"]
        if args.delay:
            time.sleep(args.delay)
        result = verify(item["claim"], row["used"], provider,
                        mode=GroundingPolicy.STANDARD)
        statuses = [claim.status for claim in result.claims]
        predicted = (combine(statuses) if statuses
                     else map_status(result.status))
        results.append({
            "id": item["id"],
            "entry_id": item["entry_id"],
            "label": item["label"],
            "predicted": predicted,
            "judge_status": result.status,
            "prompt_version": result.prompt_version,
            "model": result.model,
            "reason": result.reason,
            "claim": item["claim"],
        })
        print(f"{item['id']} {item['label']:11s} -> {predicted:11s} "
              f"({result.status})")

    agreement_rate = agreement(results)
    kappa_value = kappa(results)
    valid = [row for row in results if row["predicted"] in CLASSES]
    coverage = len(valid) / len(results) if results else 0.0
    counts = {name: sum(1 for row in results if row["label"] == name)
              for name in CLASSES}
    recalls = {name: per_class(results)[name]["recall"] for name in CLASSES}
    human_reviewed = labels.get("human_reviewed") is True
    enabled = decide(labels, agreement_rate, coverage, len(results),
                     counts, kappa_value, recalls)
    from basilisk.settings import get_settings

    try:
        meta = json.loads(get_settings().meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or not isinstance(meta.get("books", []), list):
            raise ValueError("malformed index metadata")
        corpus = {"build": meta.get("build"),
                  "corpus_revision": meta.get("corpus_revision"),
                  "content_hash": meta.get("content_hash"),
                  "books": sorted(Path(book).name for book in meta.get("books", [])),
                  "count": meta.get("count")}
    except (OSError, ValueError, TypeError, AttributeError):
        corpus = {"status": "missing"}
    report = {
        "task": "P03.M04.S01.T03",
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "labels": _display_path(args.labels),
        "labels_sha256": hashlib.sha256(
            Path(args.labels).read_bytes()).hexdigest(),
        "baseline_sha256": hashlib.sha256(
            Path(args.baseline).read_bytes()).hexdigest(),
        "corpus": corpus,
        "label_status": labels.get("status"),
        "human_reviewed": human_reviewed,
        "labels_authored_by": labels.get("labels_authored_by"),
        "provider": args.provider,
        "model": getattr(provider, "model", None),
        "prompt_version": next((row["prompt_version"] for row in results
                                if row["prompt_version"]), None),
        "n": len(results),
        "valid": len(valid),
        "coverage": round(coverage, 6),
        "agreement": (round(agreement_rate, 6)
                      if agreement_rate is not None else None),
        "kappa": kappa_value,
        "per_class": per_class(results),
        "confusion": confusion(results),
        "errors": [row for row in results
                   if row["predicted"] not in CLASSES
                   or row["predicted"] != row["label"]],
        "threshold": THRESHOLD,
        "enabled": enabled,
        "replaces_deterministic_gates": False,
        "decision": _decision(labels, enabled, coverage, len(results),
                              counts, kappa_value, agreement_rate, recalls),
        "results": results,
    }
    agreement_text = ("n/a" if agreement_rate is None
                      else f"{agreement_rate:.3f}")
    print(f"\nagreement {agreement_text} | kappa {kappa_value} | "
          f"coverage {coverage:.3f} | human_reviewed {human_reviewed} | "
          f"{'ENABLED' if enabled else 'REPORT-ONLY'}")
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                       encoding="utf-8")
    if not enabled:
        print("L2 remains auxiliary; deterministic gates are unchanged.")


if __name__ == "__main__":
    main()
