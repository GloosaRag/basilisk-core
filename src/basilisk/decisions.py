"""Where Jev judge decisions go (TZ C3.4, audit CORE-14).

Intent, gate and matter-scan decisions are a replay/debug trail. The
library used to append them to <data>/decisions.jsonl on every call:
raw user queries landed on disk in a server (PII), and a read-only data
volume made each write raise inside the gate — which then silently fell
back to ungated hits. Now the trail is a port:

- library default: no sink, nothing is written;
- CLIs (`ask.py`, `python -m basilisk.ingest`) install `cli_sink()`, a JSONL
  file under the data dir when BASILISK_DECISION_LOG is on;
- a server binds its own sink per request (`BoundSink(sink,
  request_id=...)`).

Recording never affects a decision: `emit()` swallows any sink failure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from .settings import Settings, get_settings

log = logging.getLogger(__name__)


class DecisionSink(Protocol):
    def record(self, entry: Mapping[str, Any]) -> None: ...


class NullSink:
    """Records nothing (explicit form of the library default)."""

    def record(self, entry: Mapping[str, Any]) -> None:
        return None


def redact_query(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Entry without the raw query: a short hash (to group repeats) and
    its length instead. Pure."""
    out = dict(entry)
    query = out.pop("query", None)
    if isinstance(query, str):
        out["query_sha256"] = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        out["query_chars"] = len(query)
    return out


class JsonlSink:
    """Append-only JSONL; one line per decision, thread-safe.

    Raw query text is kept only with include_query=True (a local debugging
    choice); by default it is replaced by a hash and a length.
    """

    def __init__(self, path: Path, *, include_query: bool = False) -> None:
        self.path = Path(path)
        self.include_query = include_query
        self._lock = threading.Lock()

    def record(self, entry: Mapping[str, Any]) -> None:
        row = dict(entry) if self.include_query else redact_query(entry)
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)


class BoundSink:
    """Adds fixed fields (e.g. request_id) to every entry of `sink`."""

    def __init__(self, sink: DecisionSink, **fields: Any) -> None:
        self.sink, self.fields = sink, fields

    def record(self, entry: Mapping[str, Any]) -> None:
        self.sink.record({**entry, **self.fields})


def emit(sink: DecisionSink | None, entry: Mapping[str, Any]) -> None:
    """Record `entry` if a sink is installed. Never raises: a full disk or
    a read-only volume must not turn a judge decision into a failure."""
    if sink is None:
        return
    try:
        sink.record(entry)
    except Exception as e:
        log.warning("decision sink failed (%s); decision kept", type(e).__name__)


def cli_sink(settings: Settings | None = None, *,
             include_query: bool = False) -> DecisionSink:
    """CLI trail: <data>/decisions.jsonl when Settings.decision_log
    (BASILISK_DECISION_LOG, default on), else nothing."""
    settings = settings or get_settings()
    if not settings.decision_log:
        return NullSink()
    return JsonlSink(settings.decision_log_path, include_query=include_query)
