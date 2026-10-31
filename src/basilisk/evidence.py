"""Conjunctive evidence constraints, applied before ranking (P03.M01.S01.T01)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .rulesets import RulesetRef

SOURCE_METADATA_KEYS = ("visibility", "valid_from", "valid_until")


class SourceMetadata(BaseModel):
    """Trusted service metadata; never extracted authorization from prose."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    visibility: str | None = Field(default=None, min_length=1, max_length=64)
    valid_from: date | None = None
    valid_until: date | None = None

    @field_validator("visibility")
    @classmethod
    def _visibility(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or value != value.strip()):
            raise ValueError("visibility must be trimmed and nonblank")
        return value

    @model_validator(mode="after")
    def _period(self) -> SourceMetadata:
        if self.valid_from and self.valid_until and self.valid_from > self.valid_until:
            raise ValueError("source validity period is reversed")
        return self

    def index_fields(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SourceVersion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source_id: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=128)

    @field_validator("source_id", "version")
    @classmethod
    def _identity(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("source version identity must be trimmed and nonblank")
        return value


class EvidenceFilter(BaseModel):
    """Pure constraints: None leaves a dimension open; () matches nothing.

    Caller-owned policy and request filters are ANDed. Unknown visibility or
    version never satisfies an explicit constraint. Dates are domain metadata,
    not an inferred wall clock or a universal source-authority hierarchy.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    visibility: tuple[str, ...] | None = None
    versions: tuple[SourceVersion, ...] | None = None
    ruleset: RulesetRef | None = None
    compare_editions: bool = False
    as_of: date | None = None

    @field_validator("visibility")
    @classmethod
    def _labels(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is not None and any(not v.strip() or v != v.strip() or len(v) > 64 for v in value):
            raise ValueError("visibility labels must be trimmed and nonblank")
        return value

    @model_validator(mode="after")
    def _selection(self) -> EvidenceFilter:
        if self.ruleset is not None:
            self.ruleset.require_edition()
        elif self.compare_editions:
            raise ValueError("edition comparison requires an explicit ruleset")
        if self.versions is not None:
            ids = [v.source_id for v in self.versions]
            if len(set(ids)) != len(ids):
                raise ValueError("a source version selection must identify each source once")
        return self

    def matches(self, meta: Mapping[str, Any]) -> bool:
        """Pure. Metadata errors under an explicit constraint fail closed."""
        if self.visibility is not None and meta.get("visibility") not in self.visibility:
            return False
        if self.versions is not None and not any(
                v.source_id == meta.get("sourcebook") and v.version == (
                    meta.get("source_version") or meta.get("doc_sha256")) for v in self.versions):
            return False
        if self.ruleset is not None and not self.ruleset.matches(
                meta, compare_editions=self.compare_editions):
            return False
        if self.as_of is not None:
            try:
                start = (date.fromisoformat(str(meta["valid_from"]))
                         if meta.get("valid_from") is not None else None)
                end = (date.fromisoformat(str(meta["valid_until"]))
                       if meta.get("valid_until") is not None else None)
                if start is not None and end is not None and start > end:
                    return False
                if (start is not None and self.as_of < start) or (
                        end is not None and self.as_of > end):
                    return False
            except (ValueError, TypeError):
                return False
        return True

    def fingerprint(self) -> str:
        value = self.model_dump(mode="json")
        if value["visibility"] is not None:
            value["visibility"] = sorted(set(value["visibility"]))
        if value["versions"] is not None:
            value["versions"] = sorted(value["versions"], key=lambda item: item["source_id"])
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


_filters: ContextVar[tuple[EvidenceFilter, ...]] = ContextVar("evidence_filters", default=())


def current_filters() -> tuple[EvidenceFilter, ...]:
    return _filters.get()


@contextmanager
def evidence_scope(filters: tuple[EvidenceFilter, ...]) -> Iterator[None]:
    token = _filters.set((*_filters.get(), *filters))
    try:
        yield
    finally:
        _filters.reset(token)


def filter_hits(hits: list[dict[str, Any]], filters: tuple[EvidenceFilter, ...]
                ) -> list[dict[str, Any]]:
    return [h for h in hits if all(f.matches(h.get("metadata") or {}) for f in filters)]


def within_corpus(meta: Mapping[str, Any], *, notebook: str | None,
                  workspace: str | None, sources: Sequence[str] | None,
                  system: str | None = None, content_only: bool = False) -> bool:
    """Pure. Stage output never widens the granted corpus/request filters."""
    if meta.get("notebook") != notebook:
        return False
    if workspace is not None and meta.get("workspace") not in (None, workspace):
        return False
    if (notebook is None and workspace not in (None, "local")
            and meta.get("public_namespace") is None):
        return False
    if sources is not None and meta.get("sourcebook") not in sources:
        return False
    if system is not None and meta.get("system") not in (None, system):
        return False
    return not content_only or meta.get("page_type", "Content") == "Content"


def evidence_identity(hit: Mapping[str, Any]) -> str:
    """Pure. Scores/order are not proof of evidence identity."""
    return hashlib.sha256(json.dumps([hit.get("id"), hit.get("text") or "",
        hit.get("metadata") or {}], sort_keys=True, default=str).encode()).hexdigest()


def retain_candidates(selected: list[dict[str, Any]], candidates: list[dict[str, Any]]
                      ) -> list[dict[str, Any]]:
    """Pure. A stage selects evidence, never authors source text/metadata.

    Caller snapshots candidates before invoking the stage. Scores/order are
    not proof of provenance. Full evidence identity binds text/metadata/id;
    duplicate outputs cannot inflate the context budget.
    """
    originals = {evidence_identity(h): h for h in candidates}
    seen = set()
    kept = []
    for hit in selected:
        key = evidence_identity(hit)
        if key in originals and key not in seen:
            kept.append(originals[key])
            seen.add(key)
    return kept
