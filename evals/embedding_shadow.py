#!/usr/bin/env python3
"""Qualify one pinned embedding candidate on an isolated index; never promote.

Uses actual core encoder, index publisher and golden pipeline/check_entry.
Only numeric metrics/public case IDs are written, never retrieved passages.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.run import check_entry, pipeline_hits

from basilisk import index, retrieve, settings, store
from basilisk.embedding import EmbeddingSpec
from basilisk.settings import Settings
from basilisk.snapshots import _build, checkpoint, digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def source_hashes(config, manifest):
    build = _build(manifest.get("build"))
    root = store.build_dir(config.index_dir, build)
    ledger = config.index_dir / "source-access.json"
    catalog = config.index_dir / "manifests" / (build + ".json")
    return {"pointer": digest(config.meta_path), "vectors": digest(root / store.VECTORS_FILE),
            "chunks": digest(root / store.CHUNKS_FILE),
            "ledger": digest(ledger) if ledger.exists() else None,
            "catalog": digest(catalog) if catalog.exists() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--shadow-data", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    source_root = args.source_data.resolve()
    report_path = args.report.resolve()
    require(not report_path.is_relative_to(source_root), "report must be outside primary data")
    require(not report_path.exists(), "report already exists")
    probe = Settings(data_dir=source_root)
    original = store.read_manifest(probe.meta_path)
    source_config = Settings(data_dir=source_root, embedding_model=original["model"],
        embedding_revision=(original.get("embedding") or {}).get("revision"),
        hf_offline=True, torch_threads=args.threads)
    before = source_hashes(source_config, original)
    with settings.override(source_config):
        primary = retrieve.open_index()
    require(bool(primary.rows), "a nonempty qualified source corpus is required")
    shadow = args.shadow_data is not None
    if shadow:
        target = args.shadow_data.resolve()
        require(not target.is_relative_to(source_root), "shadow must be outside primary data")
        require(not report_path.is_relative_to(target), "report must be outside shadow data")
        require(not target.exists(), "shadow directory must not exist")
        require(args.model and args.revision, "shadow requires model and immutable revision")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.mkdir(mode=0o700)
        config = Settings(data_dir=target, embedding_model=args.model,
                          embedding_revision=args.revision, hf_offline=True,
                          torch_threads=args.threads)
    else:
        require(not args.model and not args.revision, "primary uses its existing model identity")
        config = source_config
    report_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    cold_started = time.perf_counter()
    with settings.override(config):
        encode_docs, encode_queries = index.load_encoder()
        encode_queries(["protocol warmup"])
        model_ready_s = time.perf_counter() - cold_started
        build_s = None
        if shadow:
            started = time.perf_counter()
            vectors = index._unit_rows(np.asarray(encode_docs([r.text for r in primary.rows]),
                                                  dtype=np.float32))
            require(vectors.shape[0] == len(primary.rows) and np.isfinite(vectors).all(),
                    "invalid candidate vectors")
            require(np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5),
                    "candidate vectors must be unit normalized")
            source_ids = {r.metadata.get("sourcebook") for r in primary.rows}
            documents = {key: value for key, value in original.get("documents", {}).items()
                         if key in source_ids}
            languages = {key: value for key, value in original.get("languages", {}).items()
                         if key in source_ids}
            books = [str(retrieve.resolve_book_path(book, source_config.data_dir))
                     for book in original.get("books", [])]
            require(source_hashes(source_config, original) == before,
                    "primary changed during model encoding")
            with index._write_lock(config.index_dir):
                build = index._activate_build(config, primary.rows, vectors, books, languages,
                    source="embedding-shadow", documents=documents, provenance=original)
            ledger = source_config.index_dir / "source-access.json"
            if ledger.exists():
                target_ledger = config.index_dir / "source-access.json"
                target_ledger.write_bytes(ledger.read_bytes())
                target_ledger.chmod(0o600)
            checkpoint(expected_build=build)
            build_s = time.perf_counter() - started
            del vectors
        live = retrieve.open_index()
        require([r.id for r in live.rows] == [r.id for r in primary.rows], "source IDs changed")
        require([r.metadata for r in live.rows] == [r.metadata for r in primary.rows],
                "source metadata changed")
        dim = live.dim
        entries = json.loads(Path(__file__).with_name("golden_qa.json").read_text())
        rows = []
        for entry in entries:
            started = time.perf_counter()
            hits = pipeline_hits(entry, entry.get("sourcebooks"))
            elapsed = (time.perf_counter() - started) * 1000
            verdict, metrics = check_entry(entry, hits)
            rows.append({"id": entry["id"], "lang": str(entry.get("lang") or "unknown"),
                "verdict": verdict,
                "recall": metrics.get("recall"), "rr": metrics.get("rr"),
                "hit": metrics.get("hit"), "absent_ok": metrics.get("absent_ok"),
                "latency_ms": elapsed, "candidates": len(hits)})
        encode_times = []
        eligible = [entry for entry in entries if entry.get("needles")
                    and entry.get("expected_behavior") != "abstain"]
        for _ in range(3):
            for entry in eligible:
                text = retrieve._retrieval_text(entry["query"], entry["system"], "vector")
                started = time.perf_counter()
                vector = encode_queries([text])
                require(np.asarray(vector).shape == (1, dim), "query and index dimensions differ")
                encode_times.append((time.perf_counter() - started) * 1000)
        actual_manifest = store.read_manifest(config.meta_path)
        summary = {"model": config.embedding_model, "revision": config.embedding_revision,
            "dim": dim, "inference_device": "cpu", "torch_threads": args.threads,
            "entries": len(rows), "rows": len(live.rows), "shadow": shadow,
            "declared_protocol": actual_manifest.get("embedding"),
            "runtime_protocol": EmbeddingSpec.for_model(config.embedding_model, dim,
                config.embedding_revision).model_dump(exclude_none=True),
            "counts": dict(Counter(row["verdict"] for row in rows)),
            "recall": statistics.mean(row["recall"] for row in rows if row["recall"] is not None),
            "model_ready_s": model_ready_s, "shadow_build_s": build_s,
            "pipeline_p95_ms": percentile([row["latency_ms"] for row in rows], .95),
            "encode_p50_ms": statistics.median(encode_times),
            "encode_p95_ms": percentile(encode_times, .95), "encode_samples": len(encode_times),
            "rss_after_queries_bytes": psutil.Process().memory_info().rss,
            "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
            "index_vector_bytes": (store.build_dir(config.index_dir, actual_manifest["build"])
                                   / store.VECTORS_FILE).stat().st_size,
            "source_ids_metadata_equal": True, "primary_hashes": before,
            "hosted_cost_usd": 0, "corpus_id": index._content_hash(live.rows)}
        by_language = {}
        for language in sorted({row["lang"] for row in rows}):
            group = [row for row in rows if row["lang"] == language]
            recalls = [row["recall"] for row in group if row["recall"] is not None]
            by_language[language] = {"entries": len(group),
                "counts": dict(Counter(row["verdict"] for row in group)),
                "recall": statistics.mean(recalls) if recalls else None,
                "empty_results": sum(row["candidates"] == 0 for row in group)}
    require(source_hashes(source_config, original) == before, "primary index changed during shadow")
    output = {"summary": summary, "languages": by_language, "cases": rows,
        "primary_untouched": True, "promotion": False,
        "limits": ["same historical E5 document codec: no passage prefix; query prefix only",
            "card-recommended passage-prefix optimization not evaluated",
            "RU handbook absent from reference corpus; no RU quality claim",
            "model construction may auto-select device; encode explicitly moves inference to CPU",
            "RSS includes constructor/cache/build allocations; "
            "no infrastructure pricing or SaaS SLO"]}
    report_path.write_text(json.dumps(output, indent=2))
    report_path.chmod(0o600)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
