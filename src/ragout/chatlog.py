"""Step 6.4 — JSONL chat log (query -> chunks -> answer -> sources -> latency).

One JSON line appended per answered chat message. The same shape feeds the
UI debug panel (subtask 6.5) and the future answer-correctness harness, so
the schema is stable: query, chunks, answer, sources, latency + a settings
snapshot. Only successful answers are logged (errors carry no answer).

Artifact path: ``logs/chat.jsonl`` (overridable via ``RAGOUT_CHAT_LOG``).
``*.jsonl`` is gitignored — the log is a local runtime artifact, never
committed. Concurrent requests append safely: each entry is a single short
``open("a")`` write, which is atomic on POSIX for small lines; readers must
still tolerate torn trailing lines (see ``read_entries``).

Secrets: API keys NEVER appear in log lines. Callers pass only presence
flags (``{"GEMINI_API_KEY": True}``); ``build_chat_entry`` coerces them to
bools and ``strip_secrets`` drops any secret-named field that slips into
settings/hits anyway.

Schema (v1, one line):
  {"v": 1, "ts": "2026-10-20T12:00:00+00:00", "query": "...",
   "answer": "...", "chunks": [{...retrieved chunk dicts...}],
   "sources": [{"sourcebook": "srd51", "page": 105, "score": 0.83}],
   "intent": "default", "list_all": false, "k": 5, "width": 5,
   "provider": "gemini", "latency_ms": 1234,
   "settings": {"system": "dnd-5e", "books": "all", "jev": false, ...},
   "keys_present": {"GEMINI_API_KEY": true, ...}}

Example line:
  {"v": 1, "ts": "2026-10-20T12:00:00+00:00", "query": "how does grapple
  work?", "answer": "Grapple is ...", "chunks": [], "sources":
  [{"sourcebook": "srd51", "page": 105, "score": 0.83}], "intent":
  "default", "list_all": false, "k": 5, "width": 5, "provider": "gemini",
  "latency_ms": 1234, "settings": {"system": "dnd-5e", "books": "all"},
  "keys_present": {"GEMINI_API_KEY": false}}
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_CHAT_LOG_PATH = Path("logs/chat.jsonl")
LOG_PATH_ENV_VAR = "RAGOUT_CHAT_LOG"
# Lowercased secret field names — matched exactly or as a suffix after
# "_"/"-" stripping (covers GEMINI_API_KEY, apiKeys, x-api-key, ...).
_SECRET_NAMES = frozenset({
    "api_key", "api_keys", "apikey", "apikeys", "secret", "token",
    "password", "authorization", "gemini_api_key", "groq_api_key",
    "typesafe_api_key",
})


def _utc_now() -> str:
    """Current UTC timestamp (default clock; injectable via ``now``)."""
    return datetime.now(timezone.utc).isoformat()


def resolve_log_path(explicit: str | Path | None = None,
                     environ: Mapping[str, str] | None = None) -> Path:
    """Log file path: explicit arg > env > default. Pure (env injectable)."""
    env = environ if environ is not None else os.environ
    if explicit is not None:
        return Path(explicit)
    return Path(env.get(LOG_PATH_ENV_VAR, DEFAULT_CHAT_LOG_PATH))


def is_secret_key(name: str) -> bool:
    """True when a field name looks like it carries a secret. Pure."""
    canon = name.lower().replace("-", "_")
    return canon in _SECRET_NAMES or canon.endswith(("_api_key", "_secret",
                                                     "_token"))


def strip_secrets(value):
    """Recursively drop secret-named fields from JSON-ish data. Pure.

    Returns a copy with secrets removed (never redacted-in-place); caller
    visibility is the point — a missing field cannot leak, a "***" can.
    """
    if isinstance(value, dict):
        return {k: strip_secrets(v) for k, v in value.items()
                if not (isinstance(k, str) and is_secret_key(k))}
    if isinstance(value, (list, tuple)):
        return [strip_secrets(v) for v in value]
    return value


def compact_sources(hits: list[dict] | None) -> list[dict]:
    """Chunk hits -> [{sourcebook, page, score}] for the log line. Pure."""
    out = []
    for h in hits or []:
        meta = (h or {}).get("metadata", {}) or {}
        out.append({"sourcebook": meta.get("sourcebook", "?"),
                    "page": meta.get("page", "?"),
                    "score": (h or {}).get("score")})
    return out


def build_chat_entry(*, query: str, answer: str,
                     hits: list[dict] | None = None,
                     sources: list[dict] | None = None,
                     intent: str = "default", list_all: bool = False,
                     k: int = 5, width: int = 5, provider: str = "gemini",
                     latency_ms: int = 0,
                     settings: dict | None = None,
                     keys_present: dict | None = None,
                     now: Callable[[], str] | None = None) -> dict:
    """Build one JSONL-ready entry dict. Pure (clock injectable).

    ``keys_present`` values are coerced to bool, so even a real key passed
    by mistake degrades to ``True`` instead of leaking. The finished entry
    passes through ``strip_secrets`` as a second net — except ``keys_present``
    itself, whose *names* are env-var key names by design (values are safe
    bools by then).
    """
    entry = strip_secrets({
        "v": SCHEMA_VERSION,
        "ts": (now or _utc_now)(),
        "query": query,
        "answer": answer,
        "chunks": list(hits or []),
        "sources": (list(sources) if sources is not None
                    else compact_sources(hits)),
        "intent": intent,
        "list_all": bool(list_all),
        "k": k,
        "width": width,
        "provider": provider,
        "latency_ms": latency_ms,
        "settings": dict(settings or {}),
    })
    entry["keys_present"] = {str(n): bool(v)
                             for n, v in dict(keys_present or {}).items()}
    return entry


def format_entry(entry: dict) -> str:
    """Entry dict -> single JSONL line (no trailing newline). Pure."""
    return json.dumps(entry, ensure_ascii=False, default=str)


def append_entry(entry: dict, path: str | Path | None = None) -> Path | None:
    """Append one entry as a JSONL line. Never raises.

    Creates parent dirs; returns the path written, or None when the write
    failed (a broken log must never break an answered chat). One short
    ``open("a")`` write per call keeps concurrent appends safe.
    """
    target = resolve_log_path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(format_entry(entry) + "\n")
    except OSError as exc:
        log.warning("chat log append failed (%s); answer unaffected",
                    type(exc).__name__)
        return None
    return target


def read_entries(path: str | Path | None = None) -> list[dict]:
    """Read back log lines, skipping corrupted ones. Never raises.

    A torn final line (crash mid-write) or hand-edited garbage is skipped
    with a warning — the debug panel and harness must not die on one bad
    line. Missing file -> [].
    """
    target = resolve_log_path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return []
    entries = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("chat log %s line %d unreadable; skipped",
                        target, lineno)
    return entries
