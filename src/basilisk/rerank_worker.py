"""One offline CPU rerank operation in a disposable monitored process."""

from __future__ import annotations

import contextlib
import json
import resource
import sys

from .rerank import RerankPolicy


def main() -> None:
    try:
        raw = sys.stdin.buffer.read(256001)
        if len(raw) > 256000:
            raise ValueError("input size")
        request = json.loads(raw)
        policy = RerankPolicy(**request["policy"])
        passages = request["passages"]
        if not 0 < len(passages) <= policy.max_candidates:
            raise ValueError("candidate limit")
        if len(passages) * policy.max_pair_tokens > policy.max_total_tokens:
            raise ValueError("token limit")
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            from sentence_transformers import CrossEncoder

            torch.set_num_threads(2)
            model = CrossEncoder(sys.argv[1], device="cpu", local_files_only=True,
                token=False, trust_remote_code=False, max_length=policy.max_pair_tokens,
                model_kwargs={"use_safetensors": True})
            pairs = [(request["query"], text) for text in passages]
            # Measure the actual truncated tokenizer inputs used by predict.
            encoded = model.tokenizer([q for q, _ in pairs], [p for _, p in pairs],
                truncation=True, max_length=policy.max_pair_tokens, padding=False)
            tokens = sum(len(ids) for ids in encoded["input_ids"])
            if tokens > policy.max_total_tokens:
                raise ValueError("actual token limit")
            scores = model.predict(pairs, batch_size=1, show_progress_bar=False).tolist()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
        print(json.dumps({"scores": scores, "input_tokens": tokens, "peak_memory_bytes": peak}))
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__}))
        sys.exit(1)


if __name__ == "__main__":
    main()
