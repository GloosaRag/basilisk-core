"""Trusted publication metadata and request-local workspace views.

Public content is deliberately shared only after a publisher authorizes its
exact bytes and license. Private deduplication never uses that namespace.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from .parsers import DocumentFormat
from .rulesets import RulesetRef

_workspace: ContextVar[str | None] = ContextVar("basilisk_read_workspace", default=None)


@contextmanager
def workspace_scope(workspace: str) -> Iterator[None]:
    """Bind a read view, not a mutable process-wide configuration."""
    token = _workspace.set(workspace)
    try:
        yield
    finally:
        _workspace.reset(token)


def current_workspace() -> str | None:
    return _workspace.get()


class PublicLicense(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    identifier: str = Field(min_length=1, max_length=128)
    url: str = Field(pattern=r"^https://[^\s]+$", max_length=2048)
    attribution: str = Field(min_length=1, max_length=4096)
    rights_evidence: str = Field(min_length=1, max_length=2048)
    redistribution_allowed: StrictBool

    @field_validator("redistribution_allowed")
    @classmethod
    def _permission(cls, value: bool) -> bool:
        if not value:
            raise ValueError("a public corpus requires redistribution permission")
        return value

    @field_validator("identifier", "attribution", "rights_evidence")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("publication metadata must be trimmed and nonblank")
        return value


class PublicCorpusSpec(BaseModel):
    """Caller-verified permission for one immutable publication version.

    This records the publisher's evidence, not an automated legal opinion.
    A correction to bytes, rights or parsing needs another namespace version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    version: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    license: PublicLicense
    ruleset: RulesetRef
    format: DocumentFormat = "pdf"

    @field_validator("ruleset")
    @classmethod
    def _edition(cls, value: RulesetRef) -> RulesetRef:
        value.require_edition()
        return value

    @property
    def namespace(self) -> str:
        return f"public:{self.name}:{self.version}"

    @property
    def source_id(self) -> str:
        digest = hashlib.sha256(self.namespace.encode()).hexdigest()[:32]
        return f"public-{digest}"
