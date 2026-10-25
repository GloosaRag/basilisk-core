"""Domain adapters (ADR-0002): the only place domain knowledge enters."""

from .model import INTENT_LABELS, PAGE_LABELS, DomainAdapter, GroundingPolicy
from .registry import (ENTRY_POINT_GROUP, get_adapter, list_adapters,
                       register, resolve_adapter, unregister)

__all__ = [
    "DomainAdapter", "ENTRY_POINT_GROUP", "GroundingPolicy", "INTENT_LABELS",
    "PAGE_LABELS", "get_adapter", "list_adapters", "register",
    "resolve_adapter", "unregister",
]
