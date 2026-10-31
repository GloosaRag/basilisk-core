#!/usr/bin/env python3
"""Actual CPU E5/source-guide API qualification on private synthetic fixtures.

Uses an explicit deterministic extractive provider, then an actual local Flan
provider whose uncited output must remain unavailable. No hosted calls or keys.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from uuid import uuid4

from basilisk.api import (
    AccessRevokedError,
    AuthorizedCorpus,
    ExecutionContext,
    IngestRequest,
    Ports,
    RagEngine,
    SearchRequest,
    SourceSummaryRequest,
)
from basilisk.llm import Completion, LLMProvider
from basilisk.settings import Settings

TEXT = ("Grapple requires an action and a free hand. The target can attempt to escape. "
        "This synthetic document explains an encounter procedure, movement limitations "
        "and the roles of participants. It is fictional test material, not a rules reference. "
        "The guide should describe only this document and preserve its source version.")
MODEL = "google/flan-t5-small"
REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class ExtractiveProvider(LLMProvider):
    """Executable extractive algorithm, not a recorded answer or hosted model."""

    model = "local-extractive-guide-v1"

    def __init__(self):
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        context = user.split("CONTEXT:\n", 1)[1].split("\n\nQUERY:", 1)[0]
        marker = re.search(r"\[[^\]\n]+, lines\.\d+-\d+\]", context)
        require(marker is not None, "expected canonical pageless source marker")
        passage = context[marker.end():].strip()
        sentence = passage.split(". ", 1)[0].rstrip(".") + "."
        return "Generated extractive guide: " + sentence + " Sources: " + marker.group(0)


class LocalFlanProvider(LLMProvider):
    model = MODEL + "@" + REVISION

    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        require(not Path(MODEL).exists(), "local model directory would bypass the Hub pin")
        torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION,
            local_files_only=True, trust_remote_code=False)
        self.encoder = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION,
            local_files_only=True, trust_remote_code=False, use_safetensors=True).to("cpu").eval()
        self.calls = 0
        self.generated_tokens = 0

    def generate(self, messages, *, stream=False, max_tokens=None, timeout=None, schema=None):
        import torch

        self.calls += 1
        tokens = self.tokenizer("\n".join(message["content"] for message in messages),
            max_length=512, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            output = self.encoder.generate(**tokens, max_new_tokens=min(max_tokens or 128,128),
                                           do_sample=False, num_beams=1, max_time=timeout or 15)
        self.generated_tokens += int(output.shape[1])
        return Completion(self.tokenizer.decode(output[0], skip_special_tokens=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.output_root.resolve()/uuid4().hex
    repo = Path(__file__).resolve().parents[1]
    require(not root.is_relative_to(repo), "private fixtures must be outside repository")
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(mode=0o700)
    config = Settings(data_dir=root, hf_offline=True, torch_threads=2)
    allowed = True
    engine = RagEngine(config, ports=Ports(access_authorizer=lambda request, context: allowed,
                                          query_lang_detect_fn=lambda query: None))
    context = ExecutionContext(workspace="fixture-owner",
                               corpus=AuthorizedCorpus.of_notebook("guide"))
    doc = engine.ingest(IngestRequest(notebook="guide", format="txt"), TEXT.encode(),
                        context=context)
    request = SourceSummaryRequest(source_id=doc.doc_id, answer_lang="en")
    provider = ExtractiveProvider()
    summary = engine.source_summary(request, provider=provider, context=context)
    require(summary.status == "available" and summary.generated and summary.references,
            "actual extractive guide missing")
    require(all(ref.source_version == doc.sha256 for ref in summary.references),
            "summary reference lost source version")
    require(engine.source_summary(request, provider=provider, context=context) == summary
            and provider.calls == 1, "repeat did not reuse valid scoped result")
    result = engine.search(SearchRequest(query="grapple action", notebook="guide",
                           use_intent=False), context=context)
    require(result.hits and all("Generated extractive guide" not in hit.text
                               for hit in result.hits),
            "summary entered evidence retrieval")
    foreign = ExecutionContext(workspace="fixture-other", corpus=context.corpus)
    try:
        engine.source_summary(request, provider=provider, context=foreign)
    except AccessRevokedError:
        pass
    else:
        raise RuntimeError("foreign tenant read summary")
    missing = engine.source_summary(request, context=context)
    require(missing.status == "unavailable" and missing.text is None,
            "missing-provider invented text")
    local = LocalFlanProvider()
    local_result = engine.source_summary(request, provider=local, context=context)
    require(local.calls == 1 and local.generated_tokens > 0
            and local_result.status in ("available", "unavailable"),
            "actual local LLM call missing")
    if local_result.status == "unavailable":
        require(local_result.text is None and not local_result.references,
                "unverified generated output was disclosed")
    allowed = False
    try:
        engine.source_summary(request, provider=provider, context=context)
    except AccessRevokedError:
        pass
    else:
        raise RuntimeError("cached summary bypassed current ACL")
    report = {"task": "P03.M03.S02.T03", "actual_cpu_e5_upload_search": True,
        "fixture_only": True, "directory_mode": oct(root.stat().st_mode & 0o777),
        "generated_summary": summary.model_dump(mode="json"), "extractive_calls": provider.calls,
        "local_llm": {"model": local.model, "calls": local.calls,
            "generated_tokens": local.generated_tokens,
            "status": local_result.status, "reason": local_result.reason},
        "cross_tenant_denied": True, "cached_acl_denied": True,
        "summary_not_evidence": True, "hosted_cost_usd": 0,
        "limits": ["No hosted-provider quality or factual-support/entailment qualification",
            "Available example is an explicit deterministic extractive provider",
            "Local Flan result is independently reported, not replaced by fixture output",
            "No UI/backend integration, global corpus mutation, deployment or release"]}
    path = root/"report.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    path.chmod(0o600)
    print(str(path),flush=True)


if __name__ == "__main__":
    main()
