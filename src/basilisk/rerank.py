"""Opt-in bounded reranking; failure retains the original exact/RRF order."""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import suppress
from contextvars import copy_context
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import psutil

from . import cancel, diagnostics
from .context import MAX_K

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RerankPolicy:
    max_candidates: int = 20
    max_pair_tokens: int = 512
    max_total_tokens: int = 8192
    timeout_s: float = 10.0
    max_model_memory_bytes: int = 1536 * 1024 * 1024

    def __post_init__(self) -> None:
        values = (self.max_candidates, self.max_pair_tokens, self.max_total_tokens,
                  self.max_model_memory_bytes)
        if any(type(v) is not int for v in values):
            raise ValueError("rerank limits must be integers")
        if not 1 <= self.max_candidates <= MAX_K or not 32 <= self.max_pair_tokens <= 512:
            raise ValueError("rerank candidate/token limit is out of bounds")
        if not self.max_pair_tokens <= self.max_total_tokens <= 32768:
            raise ValueError("rerank total token limit is out of bounds")
        if not 16 * 1024**2 <= self.max_model_memory_bytes <= 4 * 1024**3:
            raise ValueError("rerank model memory limit is out of bounds")
        if isinstance(self.timeout_s, bool) or not math.isfinite(self.timeout_s) \
                or not 0 < self.timeout_s <= 120:
            raise ValueError("rerank timeout must be finite and within (0, 120]")


@dataclass(frozen=True)
class RerankRequest:
    query: str
    passages: tuple[str, ...]
    policy: RerankPolicy


@dataclass(frozen=True)
class RerankScores:
    scores: tuple[float, ...]
    model_id: str
    input_tokens: int
    peak_memory_bytes: int
    cost_usd: float = 0.0


class RerankProvider(Protocol):
    def rerank(self, request: RerankRequest) -> RerankScores: ...


_SLOT = threading.BoundedSemaphore(1)
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank")


def _invoke(provider: RerankProvider, request: RerankRequest) -> RerankScores:
    cancel.check("rerank")
    if not _SLOT.acquire(blocking=False):
        raise TimeoutError("rerank capacity")
    child = cancel.CancelToken(request.policy.timeout_s, parent=cancel.current())
    context = copy_context()

    def work() -> RerankScores:
        with cancel.scope(child):
            return provider.rerank(request)

    try:
        future = _POOL.submit(context.run, work)
    except BaseException:
        _SLOT.release()
        raise
    future.add_done_callback(lambda _: _SLOT.release())
    try:
        while True:
            cancel.check("rerank")
            remaining = child.remaining()
            if remaining is None or remaining <= 0:
                raise TimeoutError("rerank deadline")
            try:
                result = future.result(timeout=min(0.05, remaining))
            except TimeoutError:
                if future.done():
                    raise
                continue
            except cancel.OperationCancelled:
                cancel.check("rerank")
                raise TimeoutError("rerank deadline") from None
            cancel.check("rerank")
            if child.remaining() == 0:
                raise TimeoutError("late rerank result")
            return result
    finally:
        child.cancel()
        future.cancel()


def rerank(query: str, hits: list[dict[str, Any]], provider: RerankProvider,
           policy: RerankPolicy) -> list[dict[str, Any]]:
    """Only reorder the bounded canonical prefix; never accept provider text/ids."""
    count = min(len(hits), policy.max_candidates,
                policy.max_total_tokens // policy.max_pair_tokens)
    if not count:
        return hits
    request = RerankRequest(query=query[:2048], passages=tuple(
        str(h.get("text") or "")[:policy.max_pair_tokens * 8] for h in hits[:count]), policy=policy)
    try:
        result = _invoke(provider, request)
        if (not isinstance(result, RerankScores) or len(result.scores) != count
                or any(isinstance(v, bool) or not math.isfinite(v) for v in result.scores)
                or not result.model_id or not 0 <= result.input_tokens <= policy.max_total_tokens
                or not 0 <= result.peak_memory_bytes <= policy.max_model_memory_bytes
                or not math.isfinite(result.cost_usd) or result.cost_usd < 0):
            raise ValueError("invalid or over-budget rerank result")
        order = sorted(range(count), key=lambda i: (-result.scores[i], i))
        return [*(hits[i] for i in order), *hits[count:]]
    except cancel.OperationCancelled:
        raise
    except Exception as exc:
        cancel.check("rerank")
        log.warning("rerank degraded (%s)", type(exc).__name__)
        diagnostics.degrade("rerank")
        return hits


@dataclass(frozen=True)
class CrossEncoderReranker:
    """Offline CPU/safetensors worker; a sampled RSS guard kills excess work.

    Cold loading is measured, not hidden. No model is enabled/downloaded by
    default. Local model_path is a caller-reviewed pinned snapshot, never a
    document-supplied model name or remote-code hook.
    """

    model_path: Path
    model_id: str

    def _command(self) -> list[str]:
        return [sys.executable, "-m", "basilisk.rerank_worker", str(self.model_path.resolve())]

    def rerank(self, request: RerankRequest) -> RerankScores:
        if os.name != "posix":
            raise RuntimeError("local cross encoder worker requires POSIX process groups")
        if not self.model_path.is_dir() or not self.model_id:
            raise ValueError("rerank requires a reviewed local model snapshot")
        payload = json.dumps({"query": request.query, "passages": request.passages,
                              "policy": asdict(request.policy)}, ensure_ascii=False).encode()
        if len(payload) > 256000:
            raise ValueError("rerank input exceeds IPC budget")
        started, peak = time.monotonic(), 0
        # Unlinked private files avoid pipe backpressure and source-text logs.
        with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as output:
            source.write(payload)
            source.seek(0)
            # Fixed interpreter/module; model path is trusted config, never shell/source input.
            proc = subprocess.Popen(self._command(), stdin=source, stdout=output,  # noqa: S603
                stderr=subprocess.DEVNULL, start_new_session=True, env={
                    "PATH": os.defpath, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2",
                    "MKL_NUM_THREADS": "2", "DO_NOT_TRACK": "1"})
            try:
                monitored = psutil.Process(proc.pid)
                while proc.poll() is None:
                    cancel.check("rerank")
                    if time.monotonic() - started >= request.policy.timeout_s:
                        raise TimeoutError("cross encoder deadline")
                    try:
                        rss = monitored.memory_info().rss + sum(
                            p.memory_info().rss for p in monitored.children(recursive=True))
                        peak = max(peak, rss)
                    except psutil.NoSuchProcess:
                        pass
                    if peak > request.policy.max_model_memory_bytes:
                        raise MemoryError("cross encoder memory budget")
                    if os.fstat(output.fileno()).st_size > 65536:
                        raise ValueError("rerank output exceeds IPC budget")
                    time.sleep(0.02)
                if proc.returncode:
                    raise RuntimeError("cross encoder worker failed")
                output.seek(0)
                raw = output.read(65537)
                if len(raw) > 65536:
                    raise ValueError("rerank output exceeds IPC budget")
                result = json.loads(raw)
                peak = max(peak, int(result["peak_memory_bytes"]))
                if peak > request.policy.max_model_memory_bytes:
                    raise MemoryError("cross encoder peak memory budget")
                return RerankScores(scores=tuple(result["scores"]), model_id=self.model_id,
                    input_tokens=int(result["input_tokens"]), peak_memory_bytes=peak)
            finally:
                # Include descendants even if the worker leader already exited.
                # This is the new session/group created by this invocation only.
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
