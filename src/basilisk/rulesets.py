"""Explicit rules identity, independent of book titles and language (P02.M03.S01.T01)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RulesetRef(BaseModel):
    """A source may have an unknown edition; a rules query must select one.

    Edition identifies the rules, content_revision identifies the publication,
    and rules_pack_version identifies executable rules data. None is unknown,
    never an inferred default. Edition strings are domain-owned (D&D uses
    2014/2024); the core also supports other domains without a D&D enum.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    system: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    edition: str | None = Field(default=None, max_length=64)
    content_revision: str | None = Field(default=None, max_length=128)
    rules_pack_version: str | None = Field(default=None, max_length=128)

    @field_validator("edition", "content_revision", "rules_pack_version")
    @classmethod
    def _version_not_blank(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or value != value.strip()):
            raise ValueError("ruleset versions must be non-blank without surrounding whitespace")
        return value

    def require_edition(self) -> None:
        if self.edition is None:
            raise ValueError("select an explicit ruleset edition before querying rules")

    def matches(self, metadata: Mapping[str, Any], *, compare_editions: bool = False) -> bool:
        """Fail-closed match on explicit metadata only. Pure.

        Compare broadens only edition, never system, revisions or unknown
        sources. No title, source id, language or adapter default is consulted.
        """
        if self.edition is None or metadata.get("system") != self.system:
            return False
        edition = metadata.get("edition")
        if not isinstance(edition, str) or not edition.strip():
            return False
        if not compare_editions and edition != self.edition:
            return False
        return all(value is None or metadata.get(key) == value
                   for key, value in (("content_revision", self.content_revision),
                                      ("rules_pack_version", self.rules_pack_version)))
