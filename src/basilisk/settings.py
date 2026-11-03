"""Core runtime settings: where data lives and which models serve it.

Why: paths used to be module constants relative to the process cwd
("data/index/chroma"), so a server started from another directory silently
opened an empty index (audit CORE-45). Settings resolve to absolute paths
once, from explicit arguments or BASILISK_* env vars, and every reader asks
get_settings() at call time. Importing this module has no side effects:
nothing here writes os.environ.

Env vars (all optional):
  BASILISK_DATA_DIR         data root; default <cwd>/data, resolved absolute
  BASILISK_EMBEDDING_MODEL  encoder used for both indexing and queries
  BASILISK_EMBEDDING_REVISION  optional immutable Hub commit, shared by both
  BASILISK_DECISION_LOG     1/0 — CLIs append Jev decisions to decisions.jsonl
                          (the library itself records nothing: decisions.py)
  BASILISK_DOMAIN           domain used when a caller names none (ADR-0002);
                          unset -> the only registered domain
  BASILISK_HF_OFFLINE       1/0 — models load from the local HF cache only
                          (a missing model fails loudly / falls back, no
                          surprise download mid-request); 0 allows downloads
  BASILISK_TRANSLATE_BEAMS  MarianMT beam count; default 1 (greedy), 0 -> the
                          model's own (6); measured in ARCHITECTURE §5
  BASILISK_TRANSLATE_INT8   1/0 — dynamic int8 quantization of MarianMT
                          (default 0: translations differ by CPU engine)
  BASILISK_TRANSLATE_BUDGET_MS  time for all fan-out translations of one
                          request (default 2000); later targets get the raw query;
                          0 = no limit
  BASILISK_TORCH_THREADS    torch intra-op threads; unset or 0 -> torch default
  BASILISK_INGEST_PROFILE   baseline (default: PyMuPDF, 800/120) | experimental
                          (lets Docling and other chunk sizes through); one
                          switch back to the proven default (P02.M01.S02.T03)
  BASILISK_OCR_ENABLED      1/0 — OCR pages without a usable text layer
                          (default 1; the engine is only built when the
                          optional `ocr` extra is importable)
  BASILISK_OCR_DPI          render resolution for OCR pages; default 300
  BASILISK_OCR_MAX_PIXELS   per-page render cap, px; default 20000000
  BASILISK_OCR_MAX_PAGES    pages OCRed per document; default 50
  BASILISK_OCR_STRICT_BUDGET  1/0 — refuse the whole document when the OCR
                          page budget is hit (default 0: warn and skip the
                          remaining scan pages, keeping the text pages)
  BASILISK_OCR_PAGE_TIMEOUT_S  wall-clock cap per OCR page; default 60
  BASILISK_OCR_CPU_S        CPU seconds for the whole OCR child; default 300
  BASILISK_OCR_MEMORY_MB    address-space cap for the OCR child; default 2048
  BASILISK_OCR_THREADS      onnxruntime intra-op threads; default 1
  BASILISK_OCR_MODEL_DIR    offline model dir; unset -> wheel-bundled models
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
INGEST_PROFILES = ("baseline", "experimental")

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
    raise ValueError(f"{name} must be one of 1/0/true/false/yes/no/on/off, got {value!r}")


def _env_int(name: str, value: str | None, default: int | None) -> int | None:
    """Parse a non-negative integer env value; junk fails loudly. Pure."""
    if value is None or not value.strip():
        return default
    try:
        n = int(value.strip())
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if n < 0:
        raise ValueError(f"{name} must be >= 0, got {n}")
    return n


def _env_int_default(name: str, value: str | None, default: int) -> int:
    """_env_int with a non-None default; 0 is kept so boundaries can reject
    it instead of being silently replaced. Pure."""
    parsed = _env_int(name, value, default)
    return default if parsed is None else parsed


def _path_or_none(value: str | None) -> Path | None:
    """Blank or unset env value -> None; otherwise a Path. Pure."""
    raw = (value or "").strip()
    return Path(raw).expanduser() if raw else None


@dataclass(frozen=True)
class Settings:
    """Immutable core configuration; paths are always absolute."""

    data_dir: Path
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    decision_log: bool = True
    hf_offline: bool = True
    # T04: ready-answer cache (off by default; a product decision).
    answer_cache: bool = False
    answer_cache_size: int = 256
    default_domain: str | None = None
    translate_beams: int | None = 1  # None: the model's generation config
    translate_int8: bool = False  # opt-in: platform-dependent output
    translate_budget_ms: int = 2000  # 0: no budget
    torch_threads: int | None = None  # None: torch decides
    ingest_profile: str = "baseline"  # INGEST_PROFILES
    embedding_revision: str | None = None  # immutable HF model/tokenizer snapshot
    # OCR of pages without a usable text layer (mixed PDFs); budgets are
    # fail-safe: hitting one stops OCR and keeps the text pages.
    ocr_enabled: bool = True
    ocr_dpi: int = 300
    ocr_max_pixels: int = 20_000_000
    ocr_max_pages: int = 50
    ocr_strict_budget: bool = False  # True: a hit budget refuses the document
    ocr_page_timeout_s: int = 60
    ocr_cpu_s: int = 300
    ocr_memory_mb: int = 2048
    ocr_threads: int = 1
    ocr_model_dir: Path | None = None

    def __post_init__(self) -> None:
        if not self.embedding_model.strip():
            raise ValueError(f"embedding_model must be non-empty, got {self.embedding_model!r}")
        if self.embedding_revision is not None and not re.fullmatch(
            r"(?:[0-9a-f]{40}|[0-9a-f]{64})", self.embedding_revision
        ):
            raise ValueError("embedding_revision must be an immutable lowercase commit hash")
        if self.embedding_revision is not None and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", self.embedding_model
        ):
            raise ValueError("pinned embedding revisions require a canonical Hub model id")
        for name in ("translate_beams", "torch_threads"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be >= 1 or None, got {value}")
        if self.ingest_profile not in INGEST_PROFILES:
            raise ValueError(
                f"ingest_profile must be one of {INGEST_PROFILES}, got {self.ingest_profile!r}"
            )
        for name in (
            "ocr_dpi",
            "ocr_max_pixels",
            "ocr_max_pages",
            "ocr_page_timeout_s",
            "ocr_cpu_s",
            "ocr_memory_mb",
            "ocr_threads",
        ):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if self.translate_budget_ms < 0:
            raise ValueError(f"translate_budget_ms must be >= 0, got {self.translate_budget_ms}")
        # Resolve once: a later chdir() must not move the index.
        object.__setattr__(self, "data_dir", Path(self.data_dir).expanduser().resolve())
        if self.ocr_model_dir is not None:
            object.__setattr__(
                self, "ocr_model_dir", Path(self.ocr_model_dir).expanduser().resolve()
            )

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
    def from_env(cls, env: Mapping[str, str] | None = None, cwd: Path | None = None) -> Settings:
        """Build from BASILISK_* vars; relative data dirs anchor at `cwd`."""
        env = os.environ if env is None else env
        base = Path.cwd() if cwd is None else Path(cwd)
        raw_dir = env.get("BASILISK_DATA_DIR", "").strip()
        data_dir = Path(raw_dir).expanduser() if raw_dir else base / "data"
        if not data_dir.is_absolute():
            data_dir = base / data_dir
        model = env.get("BASILISK_EMBEDDING_MODEL", "").strip()
        return cls(
            data_dir=data_dir,
            embedding_model=model or DEFAULT_EMBEDDING_MODEL,
            embedding_revision=env.get("BASILISK_EMBEDDING_REVISION", "").strip() or None,
            decision_log=_env_bool("BASILISK_DECISION_LOG", env.get("BASILISK_DECISION_LOG"), True),
            hf_offline=_env_bool("BASILISK_HF_OFFLINE", env.get("BASILISK_HF_OFFLINE"), True),
            answer_cache=_env_bool(
                "BASILISK_ANSWER_CACHE", env.get("BASILISK_ANSWER_CACHE"), False
            ),
            answer_cache_size=_env_int(
                "BASILISK_ANSWER_CACHE_SIZE", env.get("BASILISK_ANSWER_CACHE_SIZE"), 256
            )
            or 256,
            default_domain=env.get("BASILISK_DOMAIN", "").strip() or None,
            translate_beams=_env_int(
                "BASILISK_TRANSLATE_BEAMS", env.get("BASILISK_TRANSLATE_BEAMS"), 1
            )
            or None,
            translate_int8=_env_bool(
                "BASILISK_TRANSLATE_INT8", env.get("BASILISK_TRANSLATE_INT8"), False
            ),
            translate_budget_ms=_env_int(
                "BASILISK_TRANSLATE_BUDGET_MS", env.get("BASILISK_TRANSLATE_BUDGET_MS"), 2000
            )
            or 0,
            torch_threads=_env_int(
                "BASILISK_TORCH_THREADS", env.get("BASILISK_TORCH_THREADS"), None
            )
            or None,
            ingest_profile=(env.get("BASILISK_INGEST_PROFILE", "").strip().lower() or "baseline"),
            ocr_enabled=_env_bool("BASILISK_OCR_ENABLED", env.get("BASILISK_OCR_ENABLED"), True),
            ocr_dpi=_env_int_default("BASILISK_OCR_DPI", env.get("BASILISK_OCR_DPI"), 300),
            ocr_max_pixels=_env_int_default(
                "BASILISK_OCR_MAX_PIXELS", env.get("BASILISK_OCR_MAX_PIXELS"), 20_000_000
            ),
            ocr_max_pages=_env_int_default(
                "BASILISK_OCR_MAX_PAGES", env.get("BASILISK_OCR_MAX_PAGES"), 50
            ),
            ocr_strict_budget=_env_bool(
                "BASILISK_OCR_STRICT_BUDGET", env.get("BASILISK_OCR_STRICT_BUDGET"), False
            ),
            ocr_page_timeout_s=_env_int_default(
                "BASILISK_OCR_PAGE_TIMEOUT_S", env.get("BASILISK_OCR_PAGE_TIMEOUT_S"), 60
            ),
            ocr_cpu_s=_env_int_default("BASILISK_OCR_CPU_S", env.get("BASILISK_OCR_CPU_S"), 300),
            ocr_memory_mb=_env_int_default(
                "BASILISK_OCR_MEMORY_MB", env.get("BASILISK_OCR_MEMORY_MB"), 2048
            ),
            ocr_threads=_env_int_default(
                "BASILISK_OCR_THREADS", env.get("BASILISK_OCR_THREADS"), 1
            ),
            ocr_model_dir=_path_or_none(env.get("BASILISK_OCR_MODEL_DIR")),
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
