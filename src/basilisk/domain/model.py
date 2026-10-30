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
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from basilisk.glossary import Glossary

# Core-owned taxonomies: the pipeline branches on these labels, so an
# adapter must describe every one of them and may not invent new ones.
INTENT_LABELS = ("list_all", "factual", "procedural", "out_of_scope",
                 "chitchat")
PAGE_LABELS = ("TOC", "Title", "Index", "Content", "Blank")

_REFUSABLE = frozenset({"out_of_scope", "chitchat"})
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


class StopwordPolicy(str, Enum):  # noqa: UP042
    """Which retrieval paths drop stopwords from the query (C6.7).

    OFF by default: a blind list eats words that carry meaning in other
    domains ("Is aspirin contraindicated before surgery?" loses "before",
    audit CORE-38). LEXICAL strips for BM25 only; ALL also strips the
    vector query. The Jev gate and the answer prompt always get the raw
    query, whatever the policy.
    """

    OFF = "off"
    LEXICAL = "lexical"
    ALL = "all"

    @property
    def lexical(self) -> bool:
        return self is not StopwordPolicy.OFF

    @property
    def vector(self) -> bool:
        return self is StopwordPolicy.ALL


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


_JSON_TYPES = {"object", "array", "string", "integer", "number", "boolean"}


def _check_schema(schema: Mapping[str, Any]) -> Mapping[str, Any]:
    """A settings schema is an object schema whose every property names a
    JSON type or an enum; {} = the domain offers no settings. Pure."""
    import copy

    if not schema:
        return MappingProxyType({})
    if schema.get("type") != "object" or not isinstance(
            schema.get("properties"), Mapping):
        raise ValueError("settings_schema must be a JSON Schema object with "
                         "'type': 'object' and 'properties'")
    for name, prop in schema["properties"].items():
        if not isinstance(prop, Mapping) or not (
                prop.get("type") in _JSON_TYPES or "enum" in prop):
            raise ValueError(f"settings_schema property {name!r} needs a JSON "
                             f"'type' or an 'enum'")
    return MappingProxyType(copy.deepcopy(dict(schema)))


@dataclass(frozen=True)
class TextProfile:
    """How a domain's books write entries (C4.9): ingest glues a heading
    to its entry up to the first paragraph ending in `entry_end`, splits
    lists on `bullets`, and treats a short unterminated line (< heading
    _max_chars) as a heading. The defaults are D&D's, measured on SRD 5.1.
    """

    entry_end: str = ".?!"
    bullets: tuple[str, ...] = ("•",)
    heading_max_chars: int = 80

    def __post_init__(self) -> None:
        if not self.entry_end:
            raise ValueError("entry_end must name at least one character")
        if not self.bullets or not all(b.strip() for b in self.bullets):
            raise ValueError(f"bullets must be non-blank markers, got {self.bullets!r}")
        if self.heading_max_chars < 1:
            raise ValueError(
                f"heading_max_chars must be >= 1, got {self.heading_max_chars}")


@dataclass(frozen=True)
class UnitPattern:
    """How a domain unit (a spell, a monster, an item) starts on a page
    (P02.M01.S02.T02): `head` matches one whole block. The unit's title is
    the `title` group of that block, or — `title_before` — the block just
    before it (a monster's name precedes its "Large aberration, ..." line).
    `then`, if set, must match the start of the next block on the page
    (confirmation; a unit at the page's end is taken without it)."""

    kind: str
    head: str
    title_before: bool = False
    then: str | None = None

    def __post_init__(self) -> None:
        if not self.kind.strip():
            raise ValueError("a unit pattern needs a kind")
        head = re.compile(self.head)
        if not self.title_before and "title" not in head.groupindex:
            raise ValueError(f"unit pattern {self.kind!r}: head needs a "
                             f"(?P<title>...) group or title_before=True")
        if self.then is not None:
            re.compile(self.then)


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
    stopwords: StopwordPolicy = StopwordPolicy.OFF
    # Intents answered without retrieval when the judge is confident
    # (out_of_scope, chitchat): empty context -> "Not found" (C8.2).
    refuse_intents: frozenset[str] = frozenset()
    # Language registry (C7.4): MarianMT model per (src, tgt) pair on top
    # of the core's uk/ru/en set, and the script of any language the core
    # does not know — adding a language is a change here, not in code.
    translation_models: Mapping[tuple[str, str], str] = field(
        default_factory=dict)
    language_scripts: Mapping[str, str] = field(default_factory=dict)
    # Per-request settings a client may offer for this domain, as a JSON
    # Schema object (D1.6), and the licence/usage notice per UI language.
    settings_schema: Mapping[str, Any] = field(default_factory=dict)
    disclaimer: Mapping[str, str] = field(default_factory=dict)
    blank_markers: tuple[str, ...] = ()  # lowercase text of blank pages
    legal_markers: tuple[str, ...] = ()  # lowercase text of legal pages
    text_profile: TextProfile = field(default_factory=TextProfile)
    grounding: GroundingPolicy = GroundingPolicy.LOOSE
    # Rules edition the domain's books follow (e.g. "2014"); None = unknown.
    edition: str | None = None
    # Domain units (P02.M01.S02.T02): where a unit starts, and the short
    # lines inside one that are not section headings (a stat block's
    # "Senses ..." line). Metadata only; chunk text never changes.
    unit_patterns: tuple[UnitPattern, ...] = ()
    unit_lines: str | None = None
    glossary: Glossary | None = None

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
        set_(self, "stopwords", StopwordPolicy(self.stopwords))
        refuse = frozenset(self.refuse_intents)
        if not refuse <= _REFUSABLE:
            raise ValueError(f"refuse_intents must be within "
                             f"{sorted(_REFUSABLE)}, got {sorted(refuse)}")
        set_(self, "refuse_intents", refuse)
        set_(self, "unit_patterns", tuple(self.unit_patterns))
        if self.unit_lines is not None:
            re.compile(self.unit_lines)
        models = dict(self.translation_models)
        for pair, model_id in models.items():
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or not all(_LANG_RE.match(code) for code in pair)
                    or pair[0] == pair[1]):
                raise ValueError(f"translation_models key must be a (src, tgt) "
                                 f"pair of language codes, got {pair!r}")
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError(f"translation_models[{pair!r}] must be a model id")
        set_(self, "translation_models", MappingProxyType(models))
        scripts = {lang.lower(): script.upper()
                   for lang, script in self.language_scripts.items()}
        if not all(_LANG_RE.match(lang) for lang in scripts):
            raise ValueError(f"language_scripts keys must be language codes, "
                             f"got {sorted(scripts)}")
        set_(self, "language_scripts", MappingProxyType(scripts))
        set_(self, "settings_schema", _check_schema(self.settings_schema))
        set_(self, "disclaimer", _frozen_map("disclaimer", self.disclaimer))

    def __repr__(self) -> str:
        return f"DomainAdapter(id={self.id!r}, version={self.version!r})"
