#!/usr/bin/env python3
"""Read-only primary -> shadow -> primary core API qualification, fresh processes."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.embedding_shadow import require, source_hashes

from basilisk import index, retrieve, settings, store
from basilisk.api import ExecutionContext, Ports, RagEngine, SearchRequest
from basilisk.settings import Settings


def observe(root):
    probe = Settings(data_dir=root)
    manifest = store.read_manifest(probe.meta_path)
    config = Settings(data_dir=root, embedding_model=manifest["model"],
        embedding_revision=(manifest.get("embedding") or {}).get("revision"),
        hf_offline=True, torch_threads=2)
    settings.configure(config)
    before = source_hashes(config, manifest)
    live = retrieve.open_index()
    engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda query: None))
    result = engine.search(SearchRequest(query="How does grapple work?", k=5,
                                        use_intent=False), context=ExecutionContext.local())
    require(result.hits and all(hit.source == "srd51" for hit in result.hits),
            "expected scoped real E5 API hits")
    for model, revision in (("wrong/model", config.embedding_revision),
                            (config.embedding_model, "a" * 40)):
        try:
            store.open_store(config.index_dir, config.meta_path,
                             expected_model=model, expected_revision=revision)
        except store.IndexFormatError:
            pass
        else:
            raise RuntimeError("incompatible model/revision was accepted")
    require(source_hashes(config, manifest) == before, "profile changed during readback")
    return {"build": live.version, "rows": len(live.rows), "dim": live.dim,
        "corpus_id": index._content_hash(live.rows),
        "metadata_hash": hashlib.sha256(json.dumps([r.metadata for r in live.rows],
                                                   sort_keys=True).encode()).hexdigest(),
        "hit_sources": [hit.source for hit in result.hits], "hashes": before,
        "wrong_model_revision_refused": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-data", type=Path)
    parser.add_argument("--shadow-data", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--observe", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.observe:
        print(json.dumps(observe(args.observe.resolve())))
        return
    require(args.primary_data and args.shadow_data and args.report,
            "primary, shadow and report are required")
    roots = [args.primary_data.resolve(), args.shadow_data.resolve()]
    report = args.report.resolve()
    require(roots[0] != roots[1], "profiles must be separate directories")
    require(not report.exists() and not any(report.is_relative_to(root) for root in roots),
            "report must be new and outside both profiles")
    results = []
    for root in (roots[0], roots[1], roots[0]):
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                  "--observe", str(root)], check=True,
                                 capture_output=True, text=True, timeout=180)
        results.append(json.loads(process.stdout))
    require(results[0] == results[2], "rollback did not restore the retained primary")
    require(results[0]["corpus_id"] == results[1]["corpus_id"]
            and results[0]["metadata_hash"] == results[1]["metadata_hash"],
            "shadow changed source identity/provenance")
    require(results[0]["dim"] != results[1]["dim"], "expected distinct model dimensions")
    report.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    report.write_text(json.dumps({"profiles": results, "rollback_without_upload": True,
        "primary_unchanged": True, "promotion": False, "hosted_cost_usd": 0}, indent=2))
    report.chmod(0o600)
    print("Three fresh-process API reads pass; retained primary rollback requires no upload.")


if __name__ == "__main__":
    main()
