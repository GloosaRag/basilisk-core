"""Cancellation and deadlines for one request (TZ C10.3).

Why: a client that disconnects mid-answer left the worker thread
translating, judging passages and generating for nobody; nothing bounded
a request's total time. A CancelToken is checked at every stage boundary
(intent, each translation target, search, gate, every generated chunk),
so a cancelled or late request stops within one stage step. It travels in
a ContextVar like the diagnostics trace — no signature changes below the
facade.

Checks sit OUTSIDE the fail-safe try blocks (or re-raise), so a
cancellation is never mistaken for a stage failure and "degraded" away.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

Reason = Literal["cancelled", "deadline"]


class OperationCancelled(Exception):
    """The request was cancelled or ran past its deadline."""

    def __init__(self, reason: Reason, stage: str) -> None:
        super().__init__(f"{reason} during {stage}")
        self.reason, self.stage = reason, stage


class CancelToken:
    """Thread-safe: cancel() from any thread, checks in the worker."""

    deadline: float | None  # time.monotonic() value; None = no deadline

    def __init__(self, deadline_s: float | None = None, *,
                 parent: CancelToken | None = None) -> None:
        """`parent`: the caller's token. A child stops when the parent is
        cancelled and by the earlier of the two deadlines; cancelling the
        child leaves the parent alone."""
        if deadline_s is not None and deadline_s <= 0:
            raise ValueError(f"deadline_s must be > 0, got {deadline_s}")
        self._event = threading.Event()
        self._parent = parent
        deadlines = [d for d in (
            None if deadline_s is None else time.monotonic() + deadline_s,
            None if parent is None else parent.deadline) if d is not None]
        self.deadline = min(deadlines) if deadlines else None

    def cancel(self) -> None:
        self._event.set()

    def reason(self) -> Reason | None:
        if self._event.is_set() or (self._parent is not None
                                    and self._parent.reason() == "cancelled"):
            return "cancelled"
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "deadline"
        return None

    def remaining(self) -> float | None:
        """Seconds to the deadline (None = no deadline), never negative."""
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    def check(self, stage: str) -> None:
        reason = self.reason()
        if reason is not None:
            raise OperationCancelled(reason, stage)


_CURRENT: ContextVar[CancelToken | None] = ContextVar("basilisk_cancel",
                                                      default=None)


def current() -> CancelToken | None:
    return _CURRENT.get()


@contextmanager
def scope(token: CancelToken | None) -> Iterator[None]:
    """Make `token` the current request's token inside the block."""
    handle = _CURRENT.set(token)
    try:
        yield
    finally:
        _CURRENT.reset(handle)


def check(stage: str) -> None:
    """Raise OperationCancelled if the current request should stop."""
    token = _CURRENT.get()
    if token is not None:
        token.check(stage)
