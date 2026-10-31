"""Declared embedding protocol; model names alone cannot bind tokenizer space."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

if TYPE_CHECKING:
    from .settings import Settings

_encoder_runtime: ContextVar[Settings | None] = ContextVar("encoder_runtime", default=None)


@contextmanager
def encoder_scope(config: Settings) -> Iterator[None]:
    """Pin loader identity/policy to the store's request, even during reconfiguration."""
    token = _encoder_runtime.set(config)
    try:
        yield
    finally:
        _encoder_runtime.reset(token)


def encoder_runtime() -> Settings | None:
    return _encoder_runtime.get()


REVISION_PATTERN = r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$"


class EmbeddingSpec(BaseModel):
    """Immutable manifest identity; revision pins model and bundled tokenizer."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    model: str = Field(min_length=1, max_length=2048)
    dim: int = Field(gt=0, strict=True)
    tokenizer: str = Field(min_length=1, max_length=2048)
    backend: Literal["sentence-transformers"]
    normalization: Literal["l2"]
    query_prefix: str
    revision: str | None = Field(default=None, pattern=REVISION_PATTERN)

    @model_validator(mode="after")
    def _supported(self) -> EmbeddingSpec:
        expected_prefix = "query: " if "e5" in self.model.lower() else ""
        if (self.model != self.model.strip() or self.tokenizer != self.model
                or self.query_prefix != expected_prefix):
            raise ValueError("embedding tokenizer/prefix differs from supported encoder protocol")
        return self

    @classmethod
    def for_model(cls, model: str, dim: int, revision: str | None = None) -> EmbeddingSpec:
        return cls(model=model, dim=dim, tokenizer=model, revision=revision,
                   backend="sentence-transformers", normalization="l2",
                   query_prefix="query: " if "e5" in model.lower() else "")


def validate_manifest_embedding(manifest: Mapping[str, Any], *, expected_model: str | None = None,
                                expected_revision: str | None = None) -> EmbeddingSpec | None:
    """Legacy unknown protocol may serve in legacy mode, never as a pinned model."""
    from .store import IndexFormatError

    if expected_model is not None and manifest.get("model") != expected_model:
        raise IndexFormatError("index model differs from configured encoder")
    raw = manifest.get("embedding")
    if raw is None:
        if expected_revision is not None:
            raise IndexFormatError("legacy index cannot verify the configured embedding revision")
        return None
    try:
        spec = EmbeddingSpec.model_validate(raw)
    except (ValidationError, TypeError):
        raise IndexFormatError("index embedding protocol is invalid") from None
    if spec.model != manifest.get("model") or spec.dim != manifest.get("dim"):
        raise IndexFormatError("embedding protocol differs from index model/dimension")
    if expected_model is not None and (spec.model != expected_model
                                     or spec.revision != expected_revision):
        raise IndexFormatError("index embedding identity differs from configured encoder")
    return spec
