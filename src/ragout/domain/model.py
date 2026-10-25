"""DomainAdapter: everything domain-specific, as one immutable value.

Why (ADR-0002): prompts, judge criteria and vocabulary used to be D&D
constants inside retrieve/llm/decide, so a second domain meant forking the
pipeline. The core now reads them from an adapter; the label sets the
pipeline branches on (intents, page types) stay core-owned, adapters only
describe them for their domain.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

# Core-owned taxonomies: the pipeline branches on these labels, so an
# adapter must describe every one of them and may not invent new ones.
INTENT_LABELS = ("list_all", "factual", "procedural", "out_of_scope",
                 "chitchat")
PAGE_LABELS = ("TOC", "Title", "Index", "Content", "Blank")

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_LANG_RE = re.compile(r"^[a-z]{2,3}$")


# str+Enum, not StrEnum: StrEnum changes str(member) — kept as released.
class GroundingPolicy(str, Enum):  # noqa: UP042
    """How strictly answers must stay inside the retrieved passages.

    Declared now, enforced by later tasks (C9.6, C8.4): LOOSE is today's
    behavior; STANDARD/STRICT add abstain rules and answer verification.
    """

    LOOSE = "loose"
    STANDARD = "standard"
    STRICT = "strict"


def _frozen_map(name: str, value: Mapping[str, str],
                labels: tuple[str, ...] | None = None) -> Mapping[str, str]:
    """Validate a label -> text mapping and freeze it. Pure."""
    if labels is not None and set(value) != set(labels):
        missing = sorted(set(labels) - set(value))
        extra = sorted(set(value) - set(labels))
        raise ValueError(f"{name} must describe exactly {list(labels)}; "
                         f"missing {missing}, unknown {extra}")
    for key, text in value.items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{name}[{key!r}] must be non-empty text")
    return MappingProxyType(dict(value))


@dataclass(frozen=True, eq=False)
class DomainAdapter:
    """One domain (D&D, law, ...): values the core reads, never code paths."""

    id: str  # stable; equals the stored `system` chunk metadata value
    title: Mapping[str, str]  # UI language -> display name
    version: str
    query_languages: tuple[str, ...]  # fan-out translates between these
    answer_role: str  # first line of the answer system prompt
    answer_style: str  # domain rules appended after the core rules
    intent_criteria: Mapping[str, str]  # INTENT_LABELS -> description
    page_question: str  # matter judge question, e.g. "What kind of page..."
    page_criteria: Mapping[str, str]  # PAGE_LABELS -> description
    keep_words: frozenset[str] = frozenset()  # never stopword-stripped
    blank_markers: tuple[str, ...] = ()  # lowercase text of blank pages
    legal_markers: tuple[str, ...] = ()  # lowercase text of legal pages
    grounding: GroundingPolicy = GroundingPolicy.LOOSE

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.id or ""):
            raise ValueError(
                f"adapter id must match {_ID_RE.pattern}, got {self.id!r}")
        if not self.version.strip():
            raise ValueError(f"adapter {self.id!r}: version must be non-empty")
        for name in ("answer_role", "page_question"):
            if not getattr(self, name).strip():
                raise ValueError(f"adapter {self.id!r}: {name} is empty")
        langs = tuple(self.query_languages)
        if not langs or any(not _LANG_RE.match(lang) for lang in langs):
            raise ValueError(f"adapter {self.id!r}: query_languages must be "
                             f"lowercase ISO codes, got {langs!r}")
        set_ = object.__setattr__
        set_(self, "title", _frozen_map("title", self.title))
        if not self.title:
            raise ValueError(f"adapter {self.id!r}: title is empty")
        set_(self, "query_languages", langs)
        set_(self, "intent_criteria", _frozen_map(
            "intent_criteria", self.intent_criteria, INTENT_LABELS))
        set_(self, "page_criteria", _frozen_map(
            "page_criteria", self.page_criteria, PAGE_LABELS))
        set_(self, "keep_words",
             frozenset(w.strip().lower() for w in self.keep_words if w.strip()))
        set_(self, "blank_markers",
             tuple(m.lower() for m in self.blank_markers))
        set_(self, "legal_markers",
             tuple(m.lower() for m in self.legal_markers))
        set_(self, "grounding", GroundingPolicy(self.grounding))

    def __repr__(self) -> str:
        return f"DomainAdapter(id={self.id!r}, version={self.version!r})"
