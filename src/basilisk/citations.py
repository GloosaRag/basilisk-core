"""Structured citations (TZ C9.3, audit CORE-07/19).

Why: answers cite `[book, p.N]` in free text, and clients regex-parsed
them with no way to tell a real passage from a page the model invented;
a retrieved chunk could also forge a passage header or separator inside
its own text and pass itself off as another source. Now every passage
text is neutralized before it enters the CONTEXT, and every marker in the
answer is resolved against the passages the prompt actually carried:
resolved -> Citation (chunk id, page label, quote, bbox), unresolved ->
invalid. The `[book, p.N]` format itself is unchanged (D&D prompt and
clients keep working).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# What a passage header looks like in the CONTEXT and in answers.
MARKER = re.compile(r"\[([^\[\],\n]{1,80}),\s*(?:p\.?\s*(\d{1,5})|"
                    r"lines?\.?\s*(\d{1,8})(?:\s*[-–]\s*(\d{1,8}))?)\]")
SEPARATOR_LINE = re.compile(r"^\s*-{3,}\s*$", re.MULTILINE)
QUOTE_CHARS = 200

# The model saying the context does not answer (any answer language).
_NOT_FOUND = re.compile(
    r"^\W*(not found|не знайдено|не найдено)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Citation:
    marker: str  # as written in the answer, e.g. "[srd51, p.94]"
    chunk_id: str | None
    source_id: str
    title: str  # display name of the source (the id until books get titles)
    page_label: str | None
    section: str | None
    quote: str  # the passage's opening, for hover / verification
    bbox: list[list[float]] | None
    # Provenance (P02.M01.S01.T01): additive, all optional so an index row
    # written before the keys existed still resolves.
    page_index: int | None = None
    section_path: list[str] = field(default_factory=list)
    source_version: str | None = None
    parser_version: str | None = None
    chunker_version: str | None = None
    language: str | None = None
    edition: str | None = None
    system: str | None = None
    content_revision: str | None = None
    rules_pack_version: str | None = None
    bbox_convention: str | None = None
    acl_scope: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    locator: str | None = None
    # OCR provenance (P02.M02.S02.T02): additive, defaulted for old rows.
    ocr: bool = False
    ocr_engine: str | None = None
    ocr_engine_version: str | None = None
    ocr_confidence: float | None = None
    ocr_quality: str | None = None
    ocr_lang: str | None = None


def neutralize(text: str) -> str:
    """Passage text that cannot pose as CONTEXT structure. Pure.

    A chunk could contain '---' on its own line (a fake separator) or
    '[other, p.1]' (a fake header) and make the model attribute the
    following text to another source. Brackets become parentheses and
    separator lines become spaced dashes; ordinary text is untouched.
    """
    text = MARKER.sub(lambda m: (f"({m.group(1)}, p. {m.group(2)})" if m.group(2)
                      else f"({m.group(1)}, lines. {m.group(3)}-{m.group(4) or m.group(3)})"), text)
    return SEPARATOR_LINE.sub("- - -", text)


def _quote(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= QUOTE_CHARS else flat[:QUOTE_CHARS - 1] + "…"


def _key(hit: dict[str, Any]) -> tuple[str, str] | None:
    meta = hit.get("metadata") or {}
    source = meta.get("sourcebook", hit.get("sourcebook"))
    page = meta.get("page", hit.get("page"))
    if source is None:
        return None
    if page is not None:
        return str(source).strip().lower(), str(page)
    start, end = meta.get("line_start"), meta.get("line_end")
    if not isinstance(start, int) or not isinstance(end, int) or start < 1 or end < start:
        return None
    return str(source).strip().lower(), f"lines:{start}-{end}"


def _version_identity(passage: dict[str, Any]) -> tuple[Any, ...]:
    """A marker cannot prove two different source/rules versions. Pure."""
    meta = passage.get("metadata") or {}
    return tuple(meta.get(key) for key in (
        "system", "edition", "content_revision", "rules_pack_version", "source_version"))


def resolve(answer: str, passages: Iterable[dict[str, Any]]
            ) -> tuple[list[Citation], list[str]]:
    """(citations, invalid markers) of an answer against the passages the
    prompt carried, in order of first appearance, one per (source, page)
    however the marker was spelled ("p.74", "p. 74", "p74"). Pure."""
    by_key: dict[tuple[str, str], dict[str, Any] | None] = {}
    for passage in passages:
        key = _key(passage)
        if key is not None:
            if key not in by_key:
                by_key[key] = passage
            else:
                first = by_key[key]
                if first is not None and _version_identity(first) != _version_identity(passage):
                    by_key[key] = None  # ambiguous across editions/revisions: fail closed
    found: list[Citation] = []
    invalid: list[str] = []
    seen: set[tuple[str, str]] = set()  # one citation per passage page
    for m in MARKER.finditer(answer):
        marker = m.group(0)
        position = (m.group(2) if m.group(2) is not None else
                    f"lines:{int(m.group(3))}-{int(m.group(4) or m.group(3))}")
        key = (m.group(1).strip().lower(), position)
        if key in seen:
            continue
        seen.add(key)
        hit = by_key.get(key)
        if hit is None:
            invalid.append(marker)
            continue
        meta = hit.get("metadata") or {}
        bbox = meta.get("bbox")
        page = meta.get("page")
        try:
            page_index = int(page) if page is not None else None
        except (TypeError, ValueError):
            page_index = None
        found.append(Citation(
            marker=marker, chunk_id=hit.get("id"),
            source_id=str(meta.get("sourcebook", m.group(1).strip())),
            title=str(meta.get("title") or meta.get("sourcebook")
                      or m.group(1).strip()),
            page_label=(str(meta.get("page_label") or m.group(2))
                        if page is not None else None),
            section=meta.get("section"),
            quote=_quote(str(hit.get("text") or "")),
            bbox=[list(map(float, b)) for b in bbox] if bbox else None,
            page_index=page_index,
            section_path=list(meta.get("section_path") or []),
            source_version=meta.get("source_version") or meta.get("doc_sha256"),
            parser_version=meta.get("parser_version"),
            chunker_version=meta.get("chunker_version"),
            language=meta.get("language") or meta.get("lang"),
            edition=meta.get("edition"),
            system=meta.get("system"),
            content_revision=meta.get("content_revision"),
            rules_pack_version=meta.get("rules_pack_version"),
            bbox_convention=meta.get("bbox_convention"),
            acl_scope=meta.get("acl_scope"), line_start=meta.get("line_start"),
            line_end=meta.get("line_end"), locator=meta.get("locator"),
            ocr=bool(meta.get("ocr", False)),
            ocr_engine=meta.get("ocr_engine"),
            ocr_engine_version=meta.get("ocr_engine_version"),
            ocr_confidence=meta.get("ocr_confidence"),
            ocr_quality=meta.get("ocr_quality"),
            ocr_lang=meta.get("ocr_lang")))
    return found, invalid


def says_not_found(answer: str) -> bool:
    """The machine refusal signal for a model answer. Pure."""
    return bool(_NOT_FOUND.match(answer or ""))


class StreamResolver:
    """Citations as they complete in a token stream: feed() each chunk,
    get the citations whose marker just closed (each once)."""

    def __init__(self, passages: Iterable[dict[str, Any]]) -> None:
        self._passages = list(passages)
        self._text = ""
        self._emitted: set[str | None] = set()

    def feed(self, chunk: str) -> list[Citation]:
        self._text += chunk
        found, _ = resolve(self._text, self._passages)
        new = [c for c in found if c.chunk_id not in self._emitted]
        self._emitted.update(c.chunk_id for c in new)
        return new
