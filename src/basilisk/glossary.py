"""Immutable domain terminology. Pure transformations of retrieval text only.

Aliases identify concepts, never replace one concept with another. Longest
non-overlapping phrases protect a named entity nested inside another name.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class GlossaryTerm:
    id: str
    aliases: Mapping[str, tuple[str, ...]]
    description: str
    source: str

    def __post_init__(self) -> None:
        aliases = {lang: tuple(names) for lang, names in self.aliases.items()}
        if (not self.id.strip() or not self.description.strip()
                or not self.source.strip() or not aliases
                or any(not re.fullmatch(r"[a-z]{2,3}", lang)
                       or not names or any(not n.strip() for n in names)
                       for lang, names in aliases.items())):
            raise ValueError("a glossary term needs id, aliases, description, source")
        object.__setattr__(self, "aliases", MappingProxyType(aliases))

    @property
    def labels(self) -> dict[str, str]:
        return {lang: names[0] for lang, names in self.aliases.items()}


@dataclass(frozen=True)
class TermMatch:
    start: int
    end: int
    term: GlossaryTerm


@dataclass(frozen=True)
class Glossary:
    version: str
    terms: tuple[GlossaryTerm, ...]
    lexical_language: str = "en"
    cache_key: str = field(init=False)
    _pattern: re.Pattern | None = field(init=False, repr=False, compare=False)
    _match_terms: tuple[GlossaryTerm, ...] = field(init=False, repr=False,
                                                 compare=False)

    def __post_init__(self) -> None:
        if (not self.version.strip()
                or not re.fullmatch(r"[a-z]{2,3}", self.lexical_language)):
            raise ValueError("glossary needs a version and lexical language")
        terms = tuple(self.terms)
        aliases: dict[str, GlossaryTerm] = {}
        folded: dict[str, GlossaryTerm] = {}
        if len({t.id for t in terms}) != len(terms):
            raise ValueError("duplicate glossary term id")
        for term in terms:
            for names in term.aliases.values():
                for name in names:
                    key = name.casefold()
                    if key in folded and folded[key].id != term.id:
                        raise ValueError(f"ambiguous glossary alias: {name!r}")
                    folded[key] = term
                    # Preserve spelling: casefold can add combining marks
                    # (İ -> i + dot), changing the regex's equivalence set.
                    aliases[name] = term
        # Length order is essential: 'Delayed Blast Fireball' is one name.
        ordered = sorted(aliases, key=lambda a: (-len(a), a))
        # Python IGNORECASE also equates i/İ/ı and s/ſ. Reject collisions
        # across concepts under the actual matcher, not just casefold().
        for i, alias in enumerate(ordered):
            for other in ordered[i + 1:]:
                if (aliases[alias].id != aliases[other].id
                        and re.fullmatch(re.escape(alias), other, re.IGNORECASE)):
                    raise ValueError(f"ambiguous glossary alias: {other!r}")
        pattern = "|".join(f"(?P<t{i}>{re.escape(a)})"
                           for i, a in enumerate(ordered))
        payload = [(t.id, sorted(t.aliases.items()), t.description, t.source)
                   for t in terms]
        digest = hashlib.sha256(json.dumps(
            [self.lexical_language, payload],
            ensure_ascii=False).encode()).hexdigest()[:16]
        set_ = object.__setattr__
        set_(self, "terms", terms)
        set_(self, "cache_key", f"{self.version}:{digest}")
        set_(self, "_match_terms", tuple(aliases[a] for a in ordered))
        set_(self, "_pattern", re.compile(
            rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE) if pattern else None)

    def matches(self, text: str) -> tuple[TermMatch, ...]:
        if self._pattern is None:
            return ()
        return tuple(TermMatch(m.start(), m.end(),
                               self._match_terms[int(m.lastgroup[1:])])
                     for m in self._pattern.finditer(text))

    def explain(self, alias: str) -> GlossaryTerm | None:
        """Exact alias lookup, not a claim that arbitrary prose is a term."""
        text = alias.strip()
        matches = self.matches(text)
        return (matches[0].term if len(matches) == 1
                and matches[0].start == 0 and matches[0].end == len(text)
                else None)

    def expand(self, text: str, target: str) -> str:
        """Append missing target labels; preserve the complete original text."""
        labels = dict.fromkeys(m.term.labels[target] for m in self.matches(text)
                               if target in m.term.aliases)
        additions = [label for label in labels if not re.search(
            rf"(?<!\w){re.escape(label)}(?!\w)", text, re.IGNORECASE)]
        return " ".join([text, *additions]) if additions else text

    def translate(self, text: str, src: str, tgt: str,
                  translate: Callable[[str, str, str], str]) -> str:
        """Translate prose around protected aliases; restore target labels.

        Names never enter MT, so a model cannot turn one spell into another.
        The caller retains the original query for fallback, gate and prompt.
        """
        matches = self.matches(text)
        if src == tgt or not matches:
            return text if src == tgt else translate(text, src, tgt)
        parts: list[str] = []
        pos = 0
        for match in matches:
            prose = text[pos:match.start]
            if prose.strip():
                out = translate(prose.strip(), src, tgt)
                if not out:
                    raise ValueError("empty glossary prose translation")
                prose = (prose[:len(prose) - len(prose.lstrip())] + out
                         + prose[len(prose.rstrip()):])
            parts.extend((prose, match.term.labels.get(tgt,
                          text[match.start:match.end])))
            pos = match.end
        tail = text[pos:]
        if tail.strip() and re.search(r"\w", tail):
            out = translate(tail.strip(), src, tgt)
            if not out:
                raise ValueError("empty glossary prose translation")
            tail = (tail[:len(tail) - len(tail.lstrip())] + out
                    + tail[len(tail.rstrip()):])
        return "".join(parts) + tail
