"""Durable revocation epochs and optimistic work leases (P02.M03.S02.T03).

The backend owns current role/ACL checks. Epochs prevent an older queued or
in-flight operation from publishing after deletion, even across processes.
They are not permission tokens and contain no credentials or source text.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .settings import get_settings

_guard: ContextVar[Callable[[], None] | None] = ContextVar("publication_guard", default=None)


class SourceRevokedError(RuntimeError):
    """A stale work lease or unreadable access state must fail closed."""


class AccessRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    action: Literal["read", "ingest", "export", "revoke"]
    sources: tuple[str, ...] = Field(default=(), max_length=512)


class SourceLease(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source_id: str = Field(min_length=1, max_length=128)
    source_version: str = Field(min_length=1, max_length=128)
    scope_fingerprint: str = Field(pattern=r"^[0-9a-f]{32}$")
    revision: int = Field(ge=0, strict=True)
    purpose: Literal["ingest", "derive"]
    storage_workspace: str | None = None


def source_key(source_id: str, notebook: str | None,
               workspace: str | None) -> str:
    """Pure. A foreign scope cannot revoke a same-named source."""
    return hashlib.sha256(json.dumps([workspace, notebook, source_id]).encode()).hexdigest()


def read_state() -> dict[str, Any]:
    path = get_settings().index_dir / "source-access.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(value, dict) or type(value.get("revision")) is not int
                or value["revision"] < 0
                or not isinstance(value.get("sources"), dict)
                or any(not isinstance(k, str) or type(v) is not int or v < 0
                       for k, v in value["sources"].items())):
            raise ValueError("invalid access state")
        return value
    except FileNotFoundError:
        required = (path.parent / ".sealed").exists()
        if not required and get_settings().meta_path.exists():
            try:
                from .snapshots import resolve_manifest

                current = json.loads(get_settings().meta_path.read_text(encoding="utf-8"))
                required = bool(resolve_manifest(path.parent, current).get("ledger_required"))
            except (OSError, ValueError, RuntimeError, AttributeError):
                raise SourceRevokedError("source access state is unavailable") from None
        if required:
            raise SourceRevokedError("protected index requires its current source access state") \
                from None
        return {"revision": 0, "sources": {}}
    except (OSError, ValueError, TypeError):
        raise SourceRevokedError("source access state is unavailable") from None


def revision(source_id: str, notebook: str | None, workspace: str | None,
             state: Mapping[str, Any] | None = None) -> int:
    current = read_state() if state is None else state
    return int(current["sources"].get(source_key(source_id, notebook, workspace), 0))


def require_revision(source_id: str, notebook: str | None, workspace: str | None,
                     expected: int) -> None:
    if revision(source_id, notebook, workspace) != expected:
        raise SourceRevokedError("source changed while the operation was running")


def visible(metadata: Mapping[str, Any], state: Mapping[str, Any]) -> bool:
    source = metadata.get("sourcebook")
    if source is None:
        return True
    return int(metadata.get("access_revision", 0)) >= revision(str(source),
        metadata.get("notebook"), metadata.get("workspace"), state)


def revoke_locked(source_id: str, notebook: str | None, workspace: str | None, *,
                  include_legacy: bool = False) -> int:
    """Caller holds index._write_lock, also used by writers in other processes.

    Revoke before an index removal: even if its build fails, no reader or
    old writer may use the hidden source. The monotonically increasing cutoff
    is retained; a fresh explicit upload may use the new epoch.
    """
    state = read_state()
    key = source_key(source_id, notebook, workspace)
    epoch = int(state["sources"].get(key, 0)) + 1
    state["sources"][key] = epoch
    if include_legacy and workspace is not None:
        legacy_key = source_key(source_id, notebook, None)
        state["sources"][legacy_key] = int(state["sources"].get(legacy_key, 0)) + 1
    state["revision"] += 1
    path = get_settings().index_dir / "source-access.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.chmod(0o600)
        os.replace(tmp, path)
        from .store import _sync_directory

        _sync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)
    return epoch


@contextmanager
def publication_guard(check: Callable[[], None]) -> Iterator[None]:
    previous = _guard.get()

    def combined() -> None:
        if previous is not None:
            previous()
        check()

    token = _guard.set(combined)
    try:
        yield
    finally:
        _guard.reset(token)


def check_publication() -> None:
    check = _guard.get()
    if check is not None:
        check()
