"""Follow-up questions in a conversation (TZ A7.4).

"And for a wizard?" means nothing to a search engine on its own. Before
retrieval the provider rewrites the last message into a standalone query,
using the history only to resolve references. Like translation, the
rewrite is retrieval-only: intent, the gate and the answer prompt keep
the user's raw question. Fail-safe: any failure or an implausible rewrite
searches with the raw question.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

log = logging.getLogger(__name__)

# The last turns that reach a prompt, and how much of each.
MAX_TURNS = 6
REWRITE_TURN_CHARS = 500
ANSWER_TURN_CHARS = 1500

_REWRITE_SYSTEM = (
    "You turn the user's last message into a standalone search query for a\n"
    "document search engine. Use the conversation only to resolve references\n"
    '(pronouns, "and that one?", omitted subjects). Keep the language of the\n'
    "last message and its exact terms. Do not answer the question.\n"
    "Reply with the query only, on one line.")


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    text: str


def recent(history: Sequence[Turn]) -> list[Turn]:
    """The turns that reach a prompt: the last MAX_TURNS non-empty ones.
    Pure."""
    return [t for t in history if t.text.strip()][-MAX_TURNS:]


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render(history: Sequence[Turn], limit: int) -> str:
    """'User: ...' / 'Assistant: ...' lines, each turn clipped. Pure."""
    names = {"user": "User", "assistant": "Assistant"}
    return "\n".join(f"{names[t.role]}: {_clip(t.text, limit)}"
                     for t in recent(history))


def rewrite_prompts(query: str, history: Sequence[Turn]) -> tuple[str, str]:
    """(system, user) prompts for the rewrite. Pure."""
    user = (f"CONVERSATION:\n{render(history, REWRITE_TURN_CHARS)}\n\n"
            f"LAST MESSAGE: {query}\n\nSTANDALONE QUERY:")
    return _REWRITE_SYSTEM, user


def plausible(query: str, rewritten: str | None) -> str | None:
    """The rewrite when it looks like a query, else None. Pure.

    One non-empty line, not much longer than a query can be (a model that
    answers instead of rewriting produces paragraphs).
    """
    if not rewritten:
        return None
    line = rewritten.strip().strip('"').strip()
    if not line or "\n" in line or len(line) > max(300, 3 * len(query)):
        return None
    return line


def standalone_query(query: str, history: Sequence[Turn], provider) -> str:
    """The search text for `query` in this conversation. No history ->
    the raw query, no provider call. Raises on provider errors; the caller
    falls back (pipeline.search_text)."""
    if not recent(history):
        return query
    from .llm import _messages, completion

    system, user = rewrite_prompts(query, history)
    out = completion(provider, _messages(system, user))
    return plausible(query, out.text) or query
