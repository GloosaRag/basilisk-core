"""Explicit authority of verified rule evidence (P02.M03.S01.T03).

This resolves evidence precedence, not legality of a game action. The caller
owns approval/authentication and canonical rule values. Book prose, titles,
publication dates and retrieval scores cannot grant authority.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .context import NOTEBOOK_ID_PATTERN, WORKSPACE_ID_PATTERN
from .rulesets import RulesetRef

POLICY_VERSION = "source-authority-1"
MAX_CLAIMS = 512
_LEVEL = {"base": 0, "exception": 1, "errata": 1, "override": 2}


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AuthorityRequest(_Model):
    ruleset: RulesetRef
    scope: str = Field(min_length=1, max_length=128)
    target_rule: str = Field(min_length=1, max_length=128)
    as_of: date | None = None

    @model_validator(mode="after")
    def _edition(self) -> AuthorityRequest:
        self.ruleset.require_edition()
        return self

    @field_validator("scope", "target_rule")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("authority identifiers must be non-blank and trimmed")
        return value


class AuthorityClaim(_Model):
    """Trusted caller metadata, never extracted approval from document text.

    confirmation_id refers to a catalogue verification or approval record
    binding this exact source revision, rule, scope and applicability.
    rule_value is a caller-canonical semantic value; prose inequality is not
    evidence of contradiction. Missing knowledge stays UNKNOWN.
    """

    id: str = Field(min_length=1, max_length=128)
    source_id: str = Field(min_length=1, max_length=128)
    source_version: str = Field(min_length=1, max_length=128)
    chunk_ids: tuple[str, ...] = Field(min_length=1, max_length=64)
    ruleset: RulesetRef
    workspace: str = Field(pattern=WORKSPACE_ID_PATTERN)
    notebook: str | None = Field(default=None, pattern=NOTEBOOK_ID_PATTERN)
    scope: str = Field(min_length=1, max_length=128)
    target_rule: str = Field(min_length=1, max_length=128)
    kind: Literal["base", "exception", "errata", "override", "note"]
    confirmation_id: str | None = Field(default=None, min_length=1, max_length=128)
    applicable: StrictBool | None = None
    priority: int = Field(default=0, strict=True, ge=-100, le=100)
    rule_value: str | None = Field(default=None, min_length=1, max_length=2048)
    # Domain metadata: no wall-clock default or implicit "newer wins".
    valid_from: date | None = None
    valid_until: date | None = None

    @field_validator("id", "source_id", "source_version", "scope", "target_rule",
                     "confirmation_id", "rule_value")
    @classmethod
    def _nonblank(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or value != value.strip()):
            raise ValueError("authority metadata must be non-blank and trimmed")
        return value

    @field_validator("chunk_ids")
    @classmethod
    def _chunks(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not v.strip() or v != v.strip() for v in values):
            raise ValueError("authority evidence needs non-blank chunk ids")
        return tuple(sorted(set(values)))

    @model_validator(mode="after")
    def _period(self) -> AuthorityClaim:
        if self.valid_from and self.valid_until and self.valid_from > self.valid_until:
            raise ValueError("authority validity period is reversed")
        return self


class AuthorityDecision(_Model):
    status: Literal["RESOLVED", "CONFLICT", "UNKNOWN"]
    reason: str
    rule_value: str | None = None
    selected_ids: tuple[str, ...] = ()
    contender_ids: tuple[str, ...] = ()
    policy_version: str = POLICY_VERSION
    fingerprint: str


def resolve_authority(request: AuthorityRequest,
                      claims: Sequence[AuthorityClaim]) -> AuthorityDecision:
    """Pure. Resolve only confirmed, applicable claims in one exact scope.

    No supplement-wide rank: a specific supplement exception can outrank
    a general base rule. Priority breaks ties within an authority level;
    equal-rank incompatible canonical values yield CONFLICT, never a winner
    chosen by date, retrieval order, source name or publication type.
    """
    payload = [c.model_dump(mode="json") for c in claims[:MAX_CLAIMS + 1]]
    digest = hashlib.sha256(json.dumps({"policy": POLICY_VERSION,
        "request": request.model_dump(mode="json"),
        "claims": sorted(payload, key=lambda c: json.dumps(c, sort_keys=True))},
        sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def decision(status: Literal["RESOLVED", "CONFLICT", "UNKNOWN"],
                 reason: str, ids: tuple[str, ...] = (),
                 value: str | None = None) -> AuthorityDecision:
        return AuthorityDecision(status=status, reason=reason, rule_value=value,
            selected_ids=ids if status == "RESOLVED" else (),
            contender_ids=ids, fingerprint=digest)

    if len(claims) > MAX_CLAIMS:
        return decision("UNKNOWN", "authority_capacity")
    unique: dict[str, AuthorityClaim] = {}
    for claim in claims:
        if claim.id in unique and unique[claim.id] != claim:
            return decision("UNKNOWN", "inconsistent_claim_id")
        unique[claim.id] = claim
    candidates: list[tuple[AuthorityClaim, str | None]] = []
    for claim in unique.values():
        if (claim.scope != request.scope or claim.target_rule != request.target_rule
                or not request.ruleset.matches(claim.ruleset.model_dump())
                or claim.kind == "note" or claim.confirmation_id is None
                or claim.applicable is False):
            continue
        unknown = "applicability_unknown" if claim.applicable is None else None
        if claim.valid_from or claim.valid_until:
            if request.as_of is None:
                unknown = "as_of_required"
            elif ((claim.valid_from and request.as_of < claim.valid_from)
                    or (claim.valid_until and request.as_of > claim.valid_until)):
                continue
        candidates.append((claim, unknown))
    if not candidates:
        return decision("UNKNOWN", "no_confirmed_applicable_evidence")
    def rank(claim: AuthorityClaim) -> tuple[int, int]:
        return _LEVEL[claim.kind], claim.priority

    highest = max(rank(c) for c, _ in candidates)
    winners = sorted(((c, why) for c, why in candidates if rank(c) == highest),
                     key=lambda pair: pair[0].id)
    ids = tuple(c.id for c, _ in winners)
    if unknown := next((why for _, why in winners if why), None):
        return decision("UNKNOWN", unknown, ids)
    values = {c.rule_value for c, _ in winners}
    if None in values:
        return decision("UNKNOWN", "rule_value_unknown", ids)
    if len(values) > 1:
        return decision("CONFLICT", "equal_priority_conflict", ids)
    return decision("RESOLVED", "confirmed_consistent_evidence", ids,
                    winners[0][0].rule_value)
