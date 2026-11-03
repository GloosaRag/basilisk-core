"""Per-request API keys (BYOK) for LLM providers and the Jev judge.

Why: providers used to read os.getenv() on every call, so a server running
the core in-process could only serve per-user keys by mutating the process
environment — concurrent requests raced and could use each other's keys
(audit CORE-01). Keys now travel as an explicit Credentials value; only the
CLI builds one from the environment.

Keys never appear in repr/str (logs, tracebacks): use present() to report.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

ENV_NAMES = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY",
             "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
             "typesafe": "TYPESAFE_API_KEY"}


def _clean(value: str | None) -> str | None:
    """Blank or whitespace-only keys count as missing. Pure."""
    if value is None:
        return None
    value = value.strip()
    return value or None


@dataclass(frozen=True)
class Credentials:
    """Immutable bundle of provider keys; any of them may be missing."""

    gemini: str | None = field(default=None, repr=False)
    groq: str | None = field(default=None, repr=False)
    anthropic: str | None = field(default=None, repr=False)
    openai: str | None = field(default=None, repr=False)
    typesafe: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        for name in ENV_NAMES:
            object.__setattr__(self, name, _clean(getattr(self, name)))

    def __repr__(self) -> str:
        flags = ", ".join(f"{k}={'set' if v else 'missing'}"
                          for k, v in self.present().items())
        return f"Credentials({flags})"

    __str__ = __repr__

    def present(self) -> dict[str, bool]:
        """Presence flags only — the one safe thing to log."""
        return {name: getattr(self, name) is not None for name in ENV_NAMES}

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Credentials:
        """CLI only: read GEMINI_API_KEY / GROQ_API_KEY / TYPESAFE_API_KEY."""
        env = os.environ if env is None else env
        return cls(**{name: env.get(var) for name, var in ENV_NAMES.items()})


class MissingKeyError(RuntimeError):
    """No key for an optional stage: the stage is not configured, which is
    not a failure worth a warning on every request (TZ C8.2)."""


def require_key(key: str | None, provider: str) -> str:
    """Return the key or fail loudly naming what is missing (never the key)."""
    if key:
        return key
    raise MissingKeyError(
        f"{ENV_NAMES[provider]} is missing — pass it in Credentials "
        f"(CLI: put it into .env, see .env.example)")
