"""Explicit finite query plans and caller-held, once-only execution state."""

from __future__ import annotations

import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextvars import copy_context
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from . import cancel
from .context import MAX_K

if TYPE_CHECKING:
    from .api import SearchResult


@dataclass(frozen=True)
class DecompositionPolicy:
    max_subqueries: int = 3
    max_total_candidates: int = 15
    max_total_query_chars: int = 4096
    max_planner_tokens: int = 1024
    timeout_s: float = 30

    def __post_init__(self) -> None:
        if any(type(v) is not int for v in (self.max_subqueries, self.max_total_candidates,
                self.max_total_query_chars, self.max_planner_tokens)):
            raise ValueError("decomposition limits must be integers")
        if not 1 <= self.max_subqueries <= 5 or not 1 <= self.max_total_candidates <= MAX_K:
            raise ValueError("decomposition step/candidate limit is out of bounds")
        if not 1 <= self.max_total_query_chars <= 16384 or not 1 <= self.max_planner_tokens <= 4096:
            raise ValueError("decomposition text/token limit is out of bounds")
        if isinstance(self.timeout_s, bool) or not math.isfinite(self.timeout_s) \
                or not 0 < self.timeout_s <= 120:
            raise ValueError("decomposition timeout must be within (0, 120]")


class SubqueryPlan(BaseModel):
    """Text only: no corpus overrides, URLs, tools or recursive plans."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    queries: tuple[str, ...] = Field(min_length=1, max_length=5)
    tokens_used: StrictInt = Field(default=0, ge=0)

    @field_validator("queries")
    @classmethod
    def _queries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        out = []
        for query in value:
            if not query.strip() or len(query) > 16384:
                raise ValueError("subquery must be nonblank and bounded")
            if re.search(r"\b(?:https?|ftp|file)://|\bwww\.", query, re.IGNORECASE):
                raise ValueError("query plans cannot introduce URLs")
            query = query.strip()
            if query not in out:
                out.append(query)
        return tuple(out)


@dataclass(frozen=True)
class PlanRequest:
    query: str
    max_subqueries: int
    max_total_query_chars: int
    max_tokens: int


class QueryPlanner(Protocol):
    def plan(self, request: PlanRequest) -> SubqueryPlan: ...


_SLOT = threading.BoundedSemaphore(1)
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="query-plan")


def compile_plan(query: str, planner: QueryPlanner | None, policy: DecompositionPolicy,
                 remaining_s: float) -> SubqueryPlan:
    """One planner call, never an agent/tool loop or an automatic retry."""
    cancel.check("decompose")
    if len(query) > policy.max_total_query_chars:
        raise ValueError("original query exceeds decomposition text budget")
    if planner is None:
        return SubqueryPlan(queries=(query,))
    remaining_s = min(remaining_s, policy.timeout_s)
    if remaining_s <= 0:
        raise TimeoutError("planner deadline")
    if not _SLOT.acquire(blocking=False):
        raise TimeoutError("planner capacity")
    child = cancel.CancelToken(remaining_s, parent=cancel.current())
    context = copy_context()

    def work() -> SubqueryPlan:
        with cancel.scope(child):
            return planner.plan(PlanRequest(query, policy.max_subqueries,
                policy.max_total_query_chars, policy.max_planner_tokens))

    try:
        future = _POOL.submit(context.run, work)
    except BaseException:
        _SLOT.release()
        raise
    future.add_done_callback(lambda _: _SLOT.release())
    try:
        while True:
            cancel.check("decompose")
            left = child.remaining()
            if left is None or left <= 0:
                raise TimeoutError("planner deadline")
            try:
                result = future.result(timeout=min(left, 0.05))
            except TimeoutError:
                if future.done():
                    raise
                continue
            except cancel.OperationCancelled:
                cancel.check("decompose")
                raise TimeoutError("planner deadline") from None
            cancel.check("decompose")
            if child.remaining() == 0 or not isinstance(result, SubqueryPlan):
                raise ValueError("late or untyped query plan")
            result = SubqueryPlan.model_validate(result.model_dump())
            if (len(result.queries) > policy.max_subqueries
                    or sum(map(len, result.queries)) > policy.max_total_query_chars
                    or result.tokens_used > policy.max_planner_tokens):
                raise ValueError("query plan exceeds the shared budget")
            return result
    finally:
        child.cancel()
        future.cancel()


class DecompositionState:
    """Opaque in-process continuation; never accept one from an HTTP body.

    The caller keeps this handle for retries. Completed and failed attempts are
    terminal: replay never re-executes or spends their reserved budget again.
    Durable multi-worker workflow storage belongs to the consuming service.
    """

    def __init__(self, *, binding: str, snapshot: str, plan: SubqueryPlan,
                 shares: tuple[int, ...], deadline: float, planner_tokens_reserved: int) -> None:
        self.run_id = str(uuid4())
        self.binding, self.snapshot = binding, snapshot
        self.plan, self.shares, self.deadline = plan, shares, deadline
        self.planner_tokens_reserved = planner_tokens_reserved
        self.results: dict[int, SearchResult] = {}
        self.raw_hits: dict[int, list[dict[str, Any]]] = {}
        self.errors: dict[int, str] = {}
        self.attempted: set[int] = set()
        self.lock = threading.Lock()

    @property
    def candidates_reserved(self) -> int:
        return sum(self.shares[i] for i in self.attempted)

    def remaining(self) -> float:
        return max(0, self.deadline - time.monotonic())

    def __repr__(self) -> str:
        return (f"DecompositionState(run_id={self.run_id!r}, "
                f"attempted={len(self.attempted)}, candidates_reserved={self.candidates_reserved})")
