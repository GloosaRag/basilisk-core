"""Passage selection ports; a skipped relevance filter is not verification."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from contextvars import ContextVar, copy_context
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from . import cancel

Hit = dict[str, Any]
GateStatus = Literal["off", "ok", "degraded", "failed"]


@dataclass(frozen=True)
class GateCapabilities:
    name: str
    # A caller-trusted adapter assertion, never supplied by document metadata.
    verifies_evidence: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or type(self.verifies_evidence) is not bool:
            raise ValueError("gate capabilities need a name and a boolean verification claim")


@dataclass(frozen=True)
class GatePolicy:
    timeout_s: float = 20.0  # the existing Jev stage deadline
    require_verification: bool = False

    def __post_init__(self) -> None:
        if (isinstance(self.timeout_s, bool) or not math.isfinite(self.timeout_s)
                or not 0 < self.timeout_s <= 120 or type(self.require_verification) is not bool):
            raise ValueError("gate timeout_s must be finite and within (0, 120]")


@dataclass(frozen=True)
class GateResult:
    hits: list[Hit]
    records: list[Hit] | None
    status: GateStatus


class PassageGate(Protocol):
    @property
    def capabilities(self) -> GateCapabilities: ...

    def judge(self, query: str, hits: list[Hit], *, timeout_s: float) -> GateResult:
        """Receive the raw query and already-authorized evidence only."""
        ...


@dataclass(frozen=True)
class NoOpPassageGate:
    capabilities = GateCapabilities("none")

    def judge(self, query: str, hits: list[Hit], *, timeout_s: float) -> GateResult:
        return GateResult(hits, None, "off")


@dataclass(frozen=True)
class LocalThresholdGate:
    """Select on a trusted local scorer; no claim of semantic/security proof.

    A missing/nonfinite score is unjudged, not zero. The scorer is explicit:
    vector/BM25 scores have incompatible scales, so no universal default exists.
    """

    score: Callable[[str, Hit], float]
    threshold: float
    capabilities = GateCapabilities("local-threshold")

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold):
            raise ValueError("gate threshold must be finite")

    def judge(self, query: str, hits: list[Hit], *, timeout_s: float) -> GateResult:
        end = time.monotonic() + timeout_s
        records: list[Hit] = []
        for hit in hits:
            cancel.check("gate")
            if time.monotonic() >= end:
                raise TimeoutError("local gate deadline")
            try:
                value = self.score(query, hit)
                if isinstance(value, bool) or not math.isfinite(value):
                    raise ValueError("unjudged local score")
                route = "include" if value >= self.threshold else "exclude"
            except cancel.OperationCancelled:
                raise
            except Exception:
                route = "error"
            records.append({"hit": hit, "route": route})
        status: GateStatus = ("failed" if records and all(r["route"] == "error"
                              for r in records) else "degraded")
        return GateResult([r["hit"] for r in records if r["route"] == "include"],
                          records, status)


@dataclass(frozen=True)
class JevPassageGate:
    """Wrap the existing judge/thresholds, preserving its decision records."""

    gate_fn: Callable[[str, list[Hit]], list[Hit]] | None = None
    kept_fn: Callable[[list[Hit]], list[Hit]] | None = None
    api_key: str | None = field(default=None, repr=False)
    sink: Any | None = None
    capabilities = GateCapabilities("jev", verifies_evidence=True)

    def judge(self, query: str, hits: list[Hit], *, timeout_s: float) -> GateResult:
        from .decide import gate, gate_status, kept

        with cancel.scope(cancel.CancelToken(timeout_s, parent=cancel.current())):
            records = (self.gate_fn(query, hits) if self.gate_fn is not None else
                       gate(query, hits, api_key=self.api_key,
                            **({"sink": self.sink} if self.sink is not None else {})))
        status = gate_status(records)
        return GateResult([] if status == "failed" else (self.kept_fn or kept)(records),
                          records, status)


# No unbounded queue or per-request worker accumulation on provider timeouts.
# Timed-out native work can finish, but keeps its slot until it actually exits.
_SLOTS = threading.BoundedSemaphore(4)
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="passage-gate")


class _GateWork:
    """One permit covers the adapter and all registered provider futures."""

    def __init__(self, timeout_s: float) -> None:
        self.pending = 1  # the adapter future itself
        self.lock = threading.Lock()
        # Leave time for Jev to assemble partial records before the watchdog.
        self.soft_end = time.monotonic() + timeout_s - min(0.05, timeout_s * 0.2)

    def track(self, future: Future[Any]) -> None:
        with self.lock:
            self.pending += 1
        future.add_done_callback(self.finished)

    def finished(self, future: Future[Any] | None = None) -> None:
        with self.lock:
            self.pending -= 1
            if self.pending == 0:
                _SLOTS.release()


_WORK: ContextVar[_GateWork | None] = ContextVar("passage_gate_work", default=None)


def track_provider_future(future: Future[Any]) -> None:
    """Internal Jev integration: running children retain the adapter permit."""
    work = _WORK.get()
    if work is not None:
        work.track(future)


def provider_deadline_s(default: float) -> float:
    """Pure apart from clock. Reserve a bounded partial-result assembly window."""
    work = _WORK.get()
    return default if work is None else min(default, max(0, work.soft_end - time.monotonic()))


def invoke(gate: PassageGate, query: str, hits: list[Hit], policy: GatePolicy) -> GateResult:
    """Bound optional adapters, propagate request context, discard late output."""
    cancel.check("gate")
    if not _SLOTS.acquire(blocking=False):
        raise TimeoutError("passage gate capacity")
    child = cancel.CancelToken(policy.timeout_s, parent=cancel.current())
    work_group = _GateWork(policy.timeout_s)
    context = copy_context()

    def work() -> GateResult:
        handle = _WORK.set(work_group)
        try:
            with cancel.scope(child):
                return gate.judge(query, deepcopy(hits), timeout_s=policy.timeout_s)
        finally:
            _WORK.reset(handle)

    try:
        future = _POOL.submit(context.run, work)
    except BaseException:
        work_group.finished()
        raise
    future.add_done_callback(work_group.finished)
    try:
        while True:
            cancel.check("gate")
            remaining = child.remaining()
            if remaining is None or remaining <= 0:
                raise TimeoutError("passage gate deadline")
            try:
                result = future.result(timeout=min(remaining, 0.05))
            except TimeoutError:
                if future.done():
                    raise
                continue
            except cancel.OperationCancelled:
                cancel.check("gate")  # parent cancellation must propagate
                raise TimeoutError("passage gate deadline") from None
            cancel.check("gate")
            if child.remaining() == 0:
                raise TimeoutError("late passage gate result")
            if (not isinstance(result, GateResult) or result.status not in (
                    "off", "ok", "degraded", "failed")
                    or not isinstance(result.hits, list)
                    or any(not isinstance(h, dict) for h in result.hits)
                    or (result.records is not None and (not isinstance(result.records, list)
                        or any(not isinstance(r, dict) for r in result.records)))):
                raise TypeError("untyped passage gate result")
            return result
    finally:
        child.cancel()
        future.cancel()
