#!/usr/bin/env python3
"""Local generated-context shadow: actual shared pipeline, canonical raw citations.

No serving pointer or production codec is created. Generated text stays private.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from unittest import mock
from uuid import uuid4

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.embedding_shadow import require, source_hashes
from evals.run import check_entry, compare, pipeline_hits

from basilisk import enrichment, index, retrieve, settings, store
from basilisk.settings import Settings

MODEL = "google/flan-t5-small"
REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"


def contextual_bm25(live, ranking_inputs, system, sourcebooks, content_only, notebook=None):
    """Same scoped pool and BM25 algorithm; only tokenizer input changes."""
    from rank_bm25 import BM25Okapi

    pool, ids = live.lexical_pool(notebook=notebook, system=system,
                                 sourcebooks=sourcebooks, content_only=content_only)
    tokens = [retrieve._tokenize(ranking_inputs[chunk_id]) for chunk_id in ids]
    return (BM25Okapi(tokens) if tokens else None, pool, ids)


def evaluate(live, entries, canonical, ranking_inputs=None):
    rows = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(retrieve, "open_index", return_value=live))
        if ranking_inputs is not None:
            def build(live, system, sourcebooks, content_only, notebook=None):
                return contextual_bm25(live, ranking_inputs, system, sourcebooks,
                                       content_only, notebook)
            stack.enter_context(mock.patch.object(retrieve, "_build_bm25", side_effect=build))
        for entry in entries:
            started = time.perf_counter()
            hits = pipeline_hits(entry, entry.get("sourcebooks"))
            latency = (time.perf_counter() - started) * 1000
            for hit in hits:
                original = canonical[hit["id"]]
                require(hit["text"] == original.text and hit["metadata"] == original.metadata,
                        "generated data entered citation evidence")
            verdict, metrics = check_entry(entry, hits)
            rows.append({"id": entry["id"], "lang": entry.get("lang"), "verdict": verdict,
                         "metrics": metrics, "latency_ms": latency})
    return rows


def summarize(rows):
    recalls = [row["metrics"]["recall"] for row in rows if "recall" in row["metrics"]]
    languages = {}
    for language in sorted({row["lang"] or "unknown" for row in rows}):
        group = [row for row in rows if (row["lang"] or "unknown") == language]
        values = [r["metrics"]["recall"] for r in group if "recall" in r["metrics"]]
        languages[language] = {"counts": dict(Counter(r["verdict"] for r in group)),
                               "recall": statistics.mean(values) if values else None}
    return {"counts": dict(Counter(row["verdict"] for row in rows)),
        "recall": statistics.mean(recalls) if recalls else None, "languages": languages,
        "single_pass_p95_ms": sorted(row["latency_ms"] for row in rows)[math.ceil(len(rows)*.95)-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="new private experiment directory")
    parser.add_argument("--max-chunks", type=int, default=3000)
    parser.add_argument("--deadline-s", type=int, default=900)
    args = parser.parse_args()
    source = args.source_data.resolve()
    output = args.output.resolve()
    require(not output.is_relative_to(source) and not output.exists(),
            "output must be new and outside source data")
    require(not output.is_relative_to(Path(__file__).resolve().parents[1]),
            "private experiment output must be outside repository")
    require(not Path(MODEL).exists(), "a local model directory cannot claim the Hub revision")
    require(1 <= args.max_chunks <= 5000 and 1 <= args.deadline_s <= 1800,
            "experiment budget out of bounds")
    probe = Settings(data_dir=source)
    manifest = store.read_manifest(probe.meta_path)
    config = Settings(data_dir=source, embedding_model=manifest["model"],
        embedding_revision=(manifest.get("embedding") or {}).get("revision"),
        hf_offline=True, torch_threads=2)
    settings.configure(config)
    before = source_hashes(config, manifest)
    primary = retrieve.open_index()
    require(0 < len(primary.rows) <= args.max_chunks, "corpus exceeds chunk budget")
    require(all(row.metadata.get("notebook") is None and
                row.metadata.get("workspace") in (None, "local") for row in primary.rows),
            "qualification accepts only the local library, no private notebook rows")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(mode=0o700)
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION,
        local_files_only=True, trust_remote_code=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION,
        local_files_only=True, trust_remote_code=False, use_safetensors=True).to("cpu").eval()
    generated = []
    input_count = output_count = truncated = 0
    failures = 0
    started = time.perf_counter()
    path = output / "context-rows.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        path.chmod(0o600)
        for offset in range(0, len(primary.rows), 8):
            require(time.perf_counter() - started < args.deadline_s, "generation deadline exceeded")
            batch = primary.rows[offset:offset+8]
            prompts = [enrichment.PROMPT.format(passage=row.text) for row in batch]
            lengths = [len(tokenizer.encode(prompt, truncation=False)) for prompt in prompts]
            truncated += sum(length > 512 for length in lengths)
            tokens = tokenizer(prompts, max_length=512, truncation=True,
                               padding=True, return_tensors="pt")
            with torch.inference_mode():
                result = model.generate(**tokens, max_new_tokens=48, do_sample=False,
                                        num_beams=1, max_time=30)
            texts = tokenizer.batch_decode(result, skip_special_tokens=True)
            for row, text, sequence, attention in zip(batch, texts, result,
                                                     tokens["attention_mask"], strict=True):
                used_input = int(attention.sum())
                used_output = int((sequence != tokenizer.pad_token_id).sum())
                input_count += used_input
                output_count += used_output
                try:
                    enriched = enrichment.attach(row, text, model=MODEL, revision=REVISION,
                        input_tokens=used_input, output_tokens=used_output)
                except ValueError:
                    enriched = row
                    failures += 1
                generated.append(enriched)
                stream.write(json.dumps({"id": enriched.id, "text": enriched.text,
                                         "metadata": enriched.metadata}) + "\n")
            stream.flush()
            print(json.dumps({"generated": len(generated),
                              "elapsed_s": time.perf_counter()-started}), flush=True)
    generation_s = time.perf_counter() - started
    del model, tokenizer, result, tokens
    gc.collect()
    require(source_hashes(config, manifest) == before, "primary changed during generation")
    ranking_inputs = {row.id: enrichment.ranking_text(row) for row in generated}
    encode_docs, _ = index.load_encoder()
    started = time.perf_counter()
    vectors = index._unit_rows(np.asarray(encode_docs(list(ranking_inputs.values())),
                                         dtype=np.float32))
    require(vectors.shape == primary.vectors.shape and np.isfinite(vectors).all(),
            "invalid shadow embeddings")
    build_s = time.perf_counter() - started
    canonical = {row.id: row for row in primary.rows}
    citation_rows = [enrichment.citation_row(row) for row in generated]
    require(citation_rows == primary.rows, "raw source identity changed")
    shadow = store.ExactStore("context-shadow-"+uuid4().hex, vectors, citation_rows)
    shadow._encoder_identity = primary.encoder_identity
    np.save(output / "vectors.npy", vectors)
    (output / "vectors.npy").chmod(0o600)
    entries = json.loads(Path(__file__).with_name("golden_qa.json").read_text())
    baseline = evaluate(primary, entries, canonical)
    candidate = evaluate(shadow, entries, canonical, ranking_inputs)
    require(source_hashes(config, manifest) == before, "primary changed during evaluation")
    directions = [compare(a["metrics"], b["metrics"])
                  for a,b in zip(baseline,candidate,strict=True)]
    report = {"task": "P03.M03.S02.T02", "prompt_version": enrichment.PROMPT_VERSION,
        "model": MODEL, "revision": REVISION, "rows": len(generated),
        "generation_s": generation_s, "reencode_s": build_s,
        "input_tokens": input_count, "output_tokens": output_count,
        "input_truncated_rows": truncated, "empty_invalid_fallbacks": failures,
        "budgets": {"max_chunks": args.max_chunks, "input_tokens_per_chunk": 512,
            "new_tokens_per_chunk": 48, "deadline_s": args.deadline_s,
            "batch_size": 8, "local_cpu_threads": 2, "batch_soft_max_time_s": 30},
        "baseline": summarize(baseline), "candidate": summarize(candidate),
        "directions": dict(Counter(directions)),
        "cases": [{"baseline": a,"candidate": b,"direction": d}
                   for a,b,d in zip(baseline,candidate,directions,strict=True)],
        "raw_citations_verified": True, "primary_untouched": True,
        "primary_hashes": before, "hosted_cost_usd": 0, "production_enabled": False,
        "limits": ["One EN SRD corpus with multilingual queries; RU handbook absent",
            "No neighbouring headings or generated context enters raw citations",
            "Generated ranking text is untrusted; output is not factual authority",
            "Generation/deadline max_time is cooperative, not hard worker termination",
            "No hosted provider, serving pointer, rollout or steady-state SLO"]}
    (output / "report.json").write_text(json.dumps(report,indent=2)+"\n")
    (output / "report.json").chmod(0o600)
    print(json.dumps({"baseline":report["baseline"],"candidate":report["candidate"],
                      "directions":report["directions"]}),flush=True)


if __name__ == "__main__":
    main()
