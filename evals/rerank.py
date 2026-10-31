#!/usr/bin/env python3
"""Measure one opt-in local model on fixed RRF candidates; never edit baseline."""

from __future__ import annotations

import argparse
import json
import math
import resource
import statistics
import sys
import time
from pathlib import Path

from basilisk.pipeline import QueryOptions, retrieve
from basilisk.rerank import CrossEncoderReranker, RerankPolicy, rerank


def metrics(entry: dict, ordered: list[dict], pool: list[dict], k: int) -> dict:
    """Pure. Needle recall and binary nDCG conditioned on the shared pool."""
    needles = [n.lower() for n in entry["needles"]]

    def relevant(hit):
        text = hit["text"].lower()
        return any(n in text for n in needles)

    selected = ordered[:k]
    texts = [h["text"].lower() for h in selected]
    recall = sum(any(n in text for text in texts) for n in needles) / len(needles)
    ideal_n = min(k, sum(relevant(h) for h in pool))
    ideal = sum(1 / math.log2(i + 2) for i in range(ideal_n))
    actual = sum(1 / math.log2(i + 2) for i, h in enumerate(selected) if relevant(h))
    return {"recall": recall, "ndcg": actual / ideal if ideal else 0}


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    entries = json.loads(Path(__file__).with_name("golden_qa.json").read_text())
    entries = [e for e in entries if e.get("needles") and e.get("expected_behavior") != "abstain"]
    if args.limit is not None:
        entries = entries[:args.limit]
    policy = RerankPolicy(max_candidates=16, max_total_tokens=8192, timeout_s=30)
    local = CrossEncoderReranker(args.model_path, args.model_id)

    class Capture:
        last = None

        def rerank(self, request):
            self.last = local.rerank(request)
            return self.last

    provider = Capture()
    rows = []
    for entry in entries:
        started = time.perf_counter()
        candidates = retrieve(entry["query"], QueryOptions(k=20, use_intent=False,
            use_gate=False, system=entry["system"], sourcebooks=entry.get("sourcebooks"))).hits
        baseline_ms = (time.perf_counter() - started) * 1000
        provider.last = None
        started = time.perf_counter()
        ordered = rerank(entry["query"], candidates, provider, policy)
        rerank_ms = (time.perf_counter() - started) * 1000
        row = {"id": entry["id"], "lang": entry.get("lang"), "candidates": len(candidates),
            "baseline": metrics(entry, candidates, candidates, 5),
            "rerank": metrics(entry, ordered, candidates, 5), "baseline_ms": baseline_ms,
            "rerank_ms": rerank_ms, "applied": ordered is not candidates,
            "peak_child_rss": provider.last.peak_memory_bytes if provider.last else 0,
            "tokens": provider.last.input_tokens if provider.last else 0,
            "provider_cost_usd": provider.last.cost_usd if provider.last else 0}
        rows.append(row)
        # Keep partial measurements if a later external operation is interrupted.
        args.output.write_text(json.dumps({"partial": True, "rows": rows}, indent=2))
        print(entry["id"], "applied", row["applied"], "ms", round(rerank_ms), flush=True)
    if not rows:
        raise ValueError("no eligible measured entries")
    peak_parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak_parent *= 1024
    summary = {"entries": len(rows), "model_id": args.model_id, "top_n": 16, "metric_k": 5,
        "baseline_recall": statistics.mean(r["baseline"]["recall"] for r in rows),
        "rerank_recall": statistics.mean(r["rerank"]["recall"] for r in rows),
        "baseline_ndcg": statistics.mean(r["baseline"]["ndcg"] for r in rows),
        "rerank_ndcg": statistics.mean(r["rerank"]["ndcg"] for r in rows),
        "baseline_p95_ms": p95([r["baseline_ms"] for r in rows]),
        "rerank_extra_p95_ms": p95([r["rerank_ms"] for r in rows]),
        "rerank_total_p95_ms": p95([r["baseline_ms"] + r["rerank_ms"] for r in rows]),
        "peak_parent_rss_bytes": peak_parent,
        "peak_extra_child_rss_bytes": max(r["peak_child_rss"] for r in rows),
        "provider_cost_usd": sum(r["provider_cost_usd"] for r in rows),
        "applied": sum(r["applied"] for r in rows),
        "empty_candidates": sum(not r["candidates"] for r in rows),
        "failures": sum(bool(r["candidates"]) and not r["applied"] for r in rows),
        "default_enabled": False,
        "method": ("same scoped hybrid/RRF top20 once; rerank first16; metrics@5; "
                   "cold worker per query"),
        "limits": ("candidate-conditioned binary nDCG; needle recall; excludes abstain cases; "
                   "CPU infra cost unpriced")}
    args.output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
