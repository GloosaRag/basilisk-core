"""Source-guide generation reuses the grounded answer path with bounded input/output."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from .llm import Completion, Delta, LLMProvider, Message

GUIDE_TASK = ("Write a short generated source guide: summarize only the supplied passages, "
              "mention their main topics and cite each claim using the supplied source markers. "
              "This guide helps navigate the source; "
              "it is not evidence for answering other questions.")
GUIDE_VERSION = "source-guide-v1"


class GuideUnavailable(Exception):
    """Controlled absence; contains only a fixed public reason code."""


class GuideProvider(LLMProvider):
    """One explicit provider call; limits forwarded to native provider SDKs.

    Custom providers must honour generate's token/timeout contract. Cancellation
    is checked before publication; arbitrary custom Python is not preempted.
    """

    def __init__(self, provider: LLMProvider, timeout_s: float):
        self.provider = provider
        self.context_tokens = min(provider.context_tokens, 2048)
        self.timeout_s = min(provider.timeout_s, timeout_s, 15.0)

    def generate(self, messages: Sequence[Message], *, stream: bool = False,
                 max_tokens: int | None = None, timeout: float | None = None,
                 schema: dict[str, Any] | None = None) -> Completion | Iterator[Delta]:
        return self.provider.generate(messages, stream=stream,
            max_tokens=min(max_tokens or 512, 512),
            timeout=min(timeout or self.timeout_s, self.timeout_s), schema=schema)
