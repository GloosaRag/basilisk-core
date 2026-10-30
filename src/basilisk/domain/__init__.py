"""Domain adapters (ADR-0002): the only place domain knowledge enters."""

from .model import (
    INTENT_LABELS,
    PAGE_LABELS,
    DomainAdapter,
    GroundingPolicy,
    StopwordPolicy,
    TextProfile,
    UnitPattern,
)
from .registry import (
                       ENTRY_POINT_GROUP,
                       ONLY_DOMAIN,
                       DomainRef,
                       domain_filter,
                       get_adapter,
                       list_adapters,
                       register,
                       resolve_adapter,
                       unregister,
)

__all__ = [
                       "ENTRY_POINT_GROUP",
                       "INTENT_LABELS",
                       "ONLY_DOMAIN",
                       "PAGE_LABELS",
                       "DomainAdapter",
                       "DomainRef",
                       "GroundingPolicy",
                       "StopwordPolicy",
                       "TextProfile",
                       "UnitPattern",
                       "domain_filter",
                       "get_adapter",
                       "list_adapters",
                       "register",
                       "resolve_adapter",
                       "unregister",
]
