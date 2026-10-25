"""Core runtime settings: where data lives and which models serve it.

Why: paths used to be module constants relative to the process cwd
("data/index/chroma"), so a server started from another directory silently
opened an empty index (audit CORE-45). Settings resolve to absolute paths
once, from explicit arguments or RAGOUT_* env vars, and every reader asks
get_settings() at call time. Importing this module has no side effects:
nothing here writes os.environ.

Env vars (all optional):
  RAGOUT_DATA_DIR         data root; default <cwd>/data, resolved absolute
  RAGOUT_EMBEDDING_MODEL  encoder used for both indexing and queries
  RAGOUT_DECISION_LOG     1/0 — CLIs append Jev decisions to decisions.jsonl
                          (the library itself records nothing: decisions.py)
  RAGOUT_DOMAIN           domain used when a caller names none (ADR-0002);
                          unset -> the only registered domain
  RAGOUT_HF_OFFLINE       1/0 — models load from the local HF cache only
                          (a missing model fails loudly / falls back, no
                          surprise download mid-request); 0 allows downloads
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def _env_bool(name: str, value: str | None, default: bool) -> bool:
    """Parse a boolean env value; unknown spellings fail loudly. Pure."""
    if value is None or not value.strip():
        return default
    v = value.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"{name} must be one of 1/0/true/false/yes/no/on/off, "
                     f"got {value!r}")


@dataclass(frozen=True)
class Settings:
    """Immutable core configuration; paths are always absolute."""

    data_dir: Path
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    decision_log: bool = True
    hf_offline: bool = True
    default_domain: str | None = None

    def __post_init__(self) -> None:
        if not self.embedding_model.strip():
            raise ValueError(
                f"embedding_model must be non-empty, got {self.embedding_model!r}")
        # Resolve once: a later chdir() must not move the index.
        object.__setattr__(self, "data_dir",
                           Path(self.data_dir).expanduser().resolve())

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def chroma_dir(self) -> Path:
        return self.index_dir / "chroma"

    @property
    def meta_path(self) -> Path:
        """Manifest of what the index holds (written by build_index())."""
        return self.index_dir / "meta.json"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def decision_log_path(self) -> Path:
        return self.data_dir / "decisions.jsonl"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None,
                 cwd: Path | None = None) -> Settings:
        """Build from RAGOUT_* vars; relative data dirs anchor at `cwd`."""
        env = os.environ if env is None else env
        base = Path.cwd() if cwd is None else Path(cwd)
        raw_dir = env.get("RAGOUT_DATA_DIR", "").strip()
        data_dir = Path(raw_dir).expanduser() if raw_dir else base / "data"
        if not data_dir.is_absolute():
            data_dir = base / data_dir
        model = env.get("RAGOUT_EMBEDDING_MODEL", "").strip()
        return cls(
            data_dir=data_dir,
            embedding_model=model or DEFAULT_EMBEDDING_MODEL,
            decision_log=_env_bool("RAGOUT_DECISION_LOG",
                                   env.get("RAGOUT_DECISION_LOG"), True),
            hf_offline=_env_bool("RAGOUT_HF_OFFLINE",
                                 env.get("RAGOUT_HF_OFFLINE"), True),
            default_domain=env.get("RAGOUT_DOMAIN", "").strip() or None,
        )


_lock = threading.Lock()
_current: Settings | None = None


def get_settings() -> Settings:
    """Process-wide settings; built from env on first use."""
    global _current
    if _current is None:
        with _lock:
            if _current is None:
                _current = Settings.from_env()
    return _current


def configure(settings: Settings) -> None:
    """Install settings explicitly (server startup, CLI flags)."""
    global _current
    with _lock:
        _current = settings


@contextmanager
def override(settings: Settings) -> Iterator[Settings]:
    """Temporarily install `settings` (tests); restores the previous ones."""
    global _current
    with _lock:
        previous = _current
        _current = settings
    try:
        yield settings
    finally:
        with _lock:
            _current = previous
