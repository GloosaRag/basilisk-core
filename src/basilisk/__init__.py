"""basilisk — multilingual RAG core with pluggable domain adapters.

Consumers import the public facade `basilisk.api` (ADR-0002, TZ C10.1).
"""

from importlib.metadata import PackageNotFoundError, version

try:  # the installed distribution: one source of truth (pyproject)
    __version__ = version("basilisk")
except PackageNotFoundError:  # imported from a source tree without metadata
    __version__ = "0.0.0"
