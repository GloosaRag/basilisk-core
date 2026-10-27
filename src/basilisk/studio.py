"""Studio artifacts made from a notebook's sources (TZ A8.1).

A briefing is not an answer to a question: it covers every source. So
its passages are not ranked by a query but spread across each document
(evenly by position, every document an equal share), and then go through
the same grounded answer path as ask — same prompt rules, context budget
and citation checks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .store import Row, make_hit

# Asked as the QUERY of the grounded prompt (the grounding rules say to
# answer only the QUERY, from the CONTEXT only).
BRIEFING_TASK = (
    "Write a briefing document about the sources in the CONTEXT: a short "
    "overview, then the key topics with their important details, as "
    "Markdown with headings and bullet points. Cite every statement with "
    "[book, p.N] markers. Do not add anything that is not in the CONTEXT.")


def spread(n: int, k: int) -> list[int]:
    """k positions spread evenly over range(n), first and last included
    when k > 1. Pure."""
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [0]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def briefing_passages(pool: Sequence[dict[str, Any]], ids: Sequence[str],
                      max_passages: int) -> list[dict[str, Any]]:
    """Hits for a briefing from a document pool in build order: each
    document gets an equal share of `max_passages` (at least one), spread
    over its length; documents keep their order. Pure."""
    by_doc: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for cid, chunk in zip(ids, pool, strict=True):
        by_doc.setdefault(str(chunk.get("sourcebook")), []).append((cid, chunk))
    if not by_doc:
        return []
    share = max(1, max_passages // len(by_doc))
    hits = []
    for chunks in by_doc.values():
        for pos in spread(len(chunks), share):
            cid, chunk = chunks[pos]
            meta = {f: v for f, v in chunk.items() if f != "text"}
            hits.append(make_hit(Row(cid, chunk["text"], meta), 0.0, "cosine", {}))
    return hits
