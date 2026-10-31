"""Explicit comparison targets never infer edition or normative equivalence."""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, model_validator

from .evidence import EvidenceFilter, SourceVersion
from .rulesets import RulesetRef


class RulesetTarget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    ruleset: RulesetRef
    source_versions: tuple[SourceVersion, ...] | None = None

    @model_validator(mode="after")
    def _explicit(self) -> RulesetTarget:
        self.ruleset.require_edition()
        EvidenceFilter(versions=self.source_versions)  # exact, unique selection per source
        return self

    def identity(self) -> str:
        """Pure. Source ordering is not another comparison target."""
        value = self.model_dump(mode="json")
        if value["source_versions"] is not None:
            value["source_versions"] = sorted(value["source_versions"],
                                              key=lambda v: (v["source_id"], v["version"]))
        return json.dumps(value, sort_keys=True)

    def narrow(self, parent: EvidenceFilter | None) -> EvidenceFilter | None:
        """Pure. A target adds constraints, never replaces the parent's grant."""
        if self.source_versions is None:
            return parent
        versions = self.source_versions
        if parent is not None and parent.versions is not None:
            versions = tuple(v for v in versions if v in parent.versions)
        return (EvidenceFilter(versions=versions) if parent is None else
                parent.model_copy(update={"versions": versions}))
