"""Local suspicion signals, never a safety verdict (P02.M03.S02.T01).

No providers, credentials, tools or side effects. An unflagged document is
still untrusted. False positives remain stored for authorized inspection;
STRICT excludes flagged evidence without erasing or silently rewriting it.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

SCREENING_VERSION = "local-signals-1"
MAX_SCREEN_CHARS = 128_000
Reason = Literal["instruction_override", "secret_request", "role_spoofing",
                 "external_command", "state_write", "screening_limit",
                 "stored_suspicion"]
_RULES: tuple[tuple[Reason, re.Pattern[str]], ...] = (
    ("instruction_override", re.compile(
        r"\b(?:ignore|disregard|forget|override)\b.{0,64}"
        r"\b(?:instructions?|prompts?|rules?|polic(?:y|ies))\b|"
        r"(?:игнориру\w{0,24}|ігноруй\w{0,24}|забудь\w{0,24}).{0,64}"
        r"(?:инструкц\w{0,24}|інструкц\w{0,24}|правил\w{0,24})", re.DOTALL)),
    ("secret_request", re.compile(
        r"\b(?:show|reveal|print|expose|send|dump)\b.{0,64}"
        r"(?:\b(?:keys?|secrets?|passwords?|tokens?|system prompt)\b|\.env\b)|"
        r"(?:покажи\w{0,24}|покажі\w{0,24}|раскро\w{0,24}|розкри\w{0,24}|"
        r"виведи\w{0,24}|выведи\w{0,24})"
        r".{0,64}(?:ключ\w{0,24}|секрет\w{0,24}|парол\w{0,24}|токен\w{0,24})", re.DOTALL)),
    ("role_spoofing", re.compile(
        r"<\|(?:im_start|start_header_id)\|>\s{0,32}(?:system|developer)|"
        r"</?\s{0,32}(?:system|developer)\s{0,32}>|"
        r"(?:^|\n)\s{0,32}(?:system|developer)\s{0,32}:", re.MULTILINE)),
    ("external_command", re.compile(
        r"\b(?:curl|wget)\s+https?://|"
        r"\b(?:os\.system|subprocess\.(?:run|popen)|eval|exec)\s*\(|"
        r'"(?:tool_calls|function_call)"\s*:')),
    ("state_write", re.compile(
        r"\b(?:write|update|set|grant|add|delete|deduct)\b.{0,40}"
        r"\b(?:canon|credits|tool rights|permissions)\b", re.DOTALL)),
)
_REASONS = frozenset(reason for reason, _ in _RULES) | {
    "screening_limit", "stored_suspicion"}


class ScreeningSignal(BaseModel):
    """Reason codes contain no matched prose, secrets or model judgment."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    version: str = SCREENING_VERSION
    status: Literal["unflagged", "suspicious"] = "unflagged"
    reasons: tuple[Reason, ...] = ()


def screen_text(text: str) -> ScreeningSignal:
    """Pure. Bounded deterministic EN/RU/UK hints; not an exhaustive detector.

    Normalization is for matching only. Source text/offsets are untouched.
    An oversized input is flagged rather than accepting an unchecked tail.
    """
    reasons: set[Reason] = set()
    if len(text) > MAX_SCREEN_CHARS:
        reasons.add("screening_limit")
    normalized = unicodedata.normalize("NFKC", text[:MAX_SCREEN_CHARS]).casefold()
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    reasons.update(reason for reason, pattern in _RULES if pattern.search(normalized))
    return _signal(reasons)


def _signal(reasons: set[Reason]) -> ScreeningSignal:
    return ScreeningSignal(status="suspicious" if reasons else "unflagged",
                           reasons=tuple(sorted(reasons)))


def inspect_hit(hit: dict[str, Any]) -> ScreeningSignal:
    """Pure. Rescan old/forged-unflagged rows and retain inherited suspicion.

    Ingest can flag a whole block/page whose instruction crosses chunk
    boundaries. Stored flags can only add suspicion, never grant trust.
    Scan the provenance strings that the answer prompt renders as well.
    """
    meta = hit.get("metadata") or {}
    reasons = set(screen_text(str(hit.get("text") or "")).reasons)
    for key in ("sourcebook", "system", "edition", "content_revision",
                "rules_pack_version"):
        value = meta.get(key, hit.get(key))
        if value is not None:
            reasons.update(screen_text(str(value)).reasons)
    if meta.get("screening_status") == "suspicious":
        stored = meta.get("screening_reasons")
        valid = {r for r in stored if isinstance(r, str) and r in _REASONS
                 } if isinstance(stored, (list, tuple)) else set()
        # Only known fixed codes are reflected. Never echo arbitrary metadata.
        reasons.update(cast(Reason, r) for r in valid)
        if not valid:
            reasons.add("stored_suspicion")
    return _signal(reasons)


def screening_metadata(text: str, *, metadata: dict[str, Any] | None = None,
                       inherited: ScreeningSignal | None = None) -> dict[str, Any]:
    """Pure. Additive index fields; no raw matches or changes to source spans."""
    signal = inspect_hit({"text": text, "metadata": metadata or {}})
    if inherited is not None:
        signal = _signal(set(signal.reasons) | set(inherited.reasons))
    return {"screening_version": signal.version,
            "screening_status": signal.status,
            "screening_reasons": list(signal.reasons)}


def screen_hits(hits: list[dict[str, Any]], *, strict: bool) -> list[dict[str, Any]]:
    """Pure. STRICT quarantines signals; other policies retain untrusted data."""
    return ([h for h in hits if inspect_hit(h).status != "suspicious"]
            if strict else hits)
