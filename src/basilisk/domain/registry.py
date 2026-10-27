"""Adapter registry: built-ins and plugins via the `basilisk.adapters` group.

An entry point may name a DomainAdapter instance or a zero-arg factory
returning one. A plugin that fails to load is logged and skipped (one broken
package must not take the core down); asking for its id then fails loudly
with the list of known domains — never a silent fallback to another domain.
"""

from __future__ import annotations

import logging
import threading
from importlib.metadata import entry_points

from ..settings import get_settings
from .model import DomainAdapter

log = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "basilisk.adapters"

_lock = threading.RLock()
_adapters: dict[str, DomainAdapter] = {}
_discovered = False


def register(adapter: DomainAdapter, *, replace: bool = False) -> None:
    """Add an adapter; a different adapter under a taken id is an error."""
    if not isinstance(adapter, DomainAdapter):
        raise TypeError(f"expected DomainAdapter, got {type(adapter).__name__}")
    with _lock:
        current = _adapters.get(adapter.id)
        if current is not None and current is not adapter and not replace:
            raise ValueError(f"domain {adapter.id!r} is already registered")
        _adapters[adapter.id] = adapter


def unregister(adapter_id: str) -> None:
    """Remove an adapter (tests, plugin reload). Unknown id is a no-op."""
    with _lock:
        _adapters.pop(adapter_id, None)


def _discover() -> None:
    global _discovered
    with _lock:
        if _discovered:
            return
        _discovered = True
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            try:
                obj = ep.load()
                adapter = obj if isinstance(obj, DomainAdapter) else obj()
                register(adapter)
            except Exception as e:
                log.warning("domain adapter %r not loaded (%s: %s)",
                            ep.name, type(e).__name__, e)


def list_adapters() -> list[DomainAdapter]:
    """All known adapters, sorted by id."""
    _discover()
    with _lock:
        return [_adapters[k] for k in sorted(_adapters)]


def get_adapter(adapter_id: str) -> DomainAdapter:
    """Adapter by id; unknown id -> ValueError naming the known ones."""
    _discover()
    with _lock:
        try:
            return _adapters[adapter_id]
        except KeyError:
            known = sorted(_adapters)
    raise ValueError(f"unknown domain {adapter_id!r}; known: {known}")


class _OnlyDomain:
    """Default for "caller named no domain" (distinct from None = all)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "ONLY_DOMAIN"


ONLY_DOMAIN = _OnlyDomain()
DomainRef = str | None | _OnlyDomain


def resolve_adapter(adapter_id: str | None) -> DomainAdapter:
    """Explicit id -> that adapter; None -> Settings.default_domain
    (BASILISK_DOMAIN), else the only registered adapter.

    Zero or several adapters with nothing configured fails loudly listing
    the choices: the core never guesses a domain (ADR-0002 §5).
    """
    if adapter_id is not None:
        return get_adapter(adapter_id)
    configured = get_settings().default_domain
    if configured:
        return get_adapter(configured)
    adapters = list_adapters()
    if len(adapters) == 1:
        return adapters[0]
    raise ValueError("domain not specified and "
                     f"{len(adapters)} registered: {[a.id for a in adapters]}")


def domain_filter(system: DomainRef) -> str | None:
    """Chunk `system` filter: ONLY_DOMAIN -> resolved id; None = all."""
    if isinstance(system, _OnlyDomain):
        return resolve_adapter(None).id
    return system
