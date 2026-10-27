"""Per-request trace: what degraded, how long each stage took, what was
actually searched (TZ C10.2, audit CORE-12).

Why: the fail-safe stages (translation, intent, gate) degrade silently by
design, so an answer built on the raw query or on ungated passages looked
exactly like a healthy one. Stages note into the request's Trace through
a ContextVar — no signature changes down the call chain, and code running
without a trace (CLI, scripts, tests) pays nothing.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class Trace:
    """Mutable collector for one request. Not shared between threads."""

    timings_ms: dict[str, int] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)  # ordered, unique
    retrieval_queries: dict[str, str] = field(default_factory=dict)
    # A follow-up rewritten for retrieval (TZ A7.4); None = raw query.
    standalone_query: str | None = None

    def degrade(self, stage: str) -> None:
        if stage not in self.degraded:
            self.degraded.append(stage)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a stage; repeated stages add up."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            ms = int((time.perf_counter() - t0) * 1000)
            self.timings_ms[name] = self.timings_ms.get(name, 0) + ms


_CURRENT: ContextVar[Trace | None] = ContextVar("basilisk_trace", default=None)


def current() -> Trace | None:
    return _CURRENT.get()


@contextmanager
def tracing(trace: Trace) -> Iterator[Trace]:
    """Make `trace` the current request's trace inside the block."""
    token = _CURRENT.set(trace)
    try:
        yield trace
    finally:
        _CURRENT.reset(token)


def degrade(stage: str) -> None:
    """Note a fallback in the current trace; no-op without one."""
    trace = _CURRENT.get()
    if trace is not None:
        trace.degrade(stage)


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Time a stage in the current trace; no-op without one."""
    trace = _CURRENT.get()
    if trace is None:
        yield
        return
    with trace.stage(name):
        yield


def note_standalone(text: str) -> None:
    """The standalone question retrieval used; no-op without a trace."""
    trace = _CURRENT.get()
    if trace is not None:
        trace.standalone_query = text


def note_query(lang: str, text: str) -> None:
    """The text searched for one target language; no-op without a trace."""
    trace = _CURRENT.get()
    if trace is not None:
        trace.retrieval_queries[lang] = text
