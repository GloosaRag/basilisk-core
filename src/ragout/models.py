"""Which models the core needs, whether they are cached, and pulling them.

Why (TZ C7.1, audit CORE-32): queries load models offline-first
(Settings.hf_offline), so a fresh machine or image must fetch them once,
explicitly — never as a surprise download in the middle of a request.
`ragout models pull` does that; `ragout models status` reports what is
cached without loading any weights.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from .settings import get_settings, override

log = logging.getLogger(__name__)

ModelKind = Literal["encoder", "translation"]


@dataclass(frozen=True)
class ModelSpec:
    kind: ModelKind
    model_id: str
    pair: tuple[str, str] | None = None  # translation direction

    @property
    def label(self) -> str:
        return f"{self.pair[0]}->{self.pair[1]}" if self.pair else self.kind


@dataclass(frozen=True)
class ModelState:
    spec: ModelSpec
    ok: bool
    detail: str = ""


def translation_pairs(lang_map: dict[str, str] | None) -> list[tuple[str, str]]:
    """Fan-out pairs that have a direct model. Pure given the registry.

    With an index: book languages (LangMap) x query languages. Without
    one: every pair among the adapters' query languages, so a fresh
    machine can pull before its first index build.
    """
    from .index import _query_languages, pairs_for_book_lang
    from .translate import _MARIANMT_MODELS

    if lang_map:
        wanted = [p for lang in dict.fromkeys(lang_map.values())
                  for p in pairs_for_book_lang(lang)]
    else:
        langs = _query_languages()
        wanted = [(a, b) for a in langs for b in langs if a != b]
    return [p for p in dict.fromkeys(wanted) if p in _MARIANMT_MODELS]


def required_models(lang_map: dict[str, str] | None = None) -> list[ModelSpec]:
    """Encoder + MarianMT pairs this installation needs."""
    from .translate import _MARIANMT_MODELS

    specs = [ModelSpec("encoder", get_settings().embedding_model)]
    specs += [ModelSpec("translation", _MARIANMT_MODELS[p], p)
              for p in translation_pairs(lang_map)]
    return specs


def _cached(model_id: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_id, "config.json")
    return isinstance(path, str)


def model_status(specs: list[ModelSpec],
                 probe: Callable[[str], bool] | None = None) -> list[ModelState]:
    """Cache presence per model; reads no weights, never downloads."""
    probe = probe or _cached
    states = []
    for spec in specs:
        try:
            ok = bool(probe(spec.model_id))
            states.append(ModelState(spec, ok, "" if ok else "not cached"))
        except Exception as e:
            states.append(ModelState(spec, False, type(e).__name__))
    return states


def _load(spec: ModelSpec) -> None:
    if spec.kind == "encoder":
        from .index import load_encoder

        load_encoder(spec.model_id)
        return
    from .translate import translate_result

    if spec.pair is None:
        raise ValueError(f"translation spec without a pair: {spec.model_id}")
    result = translate_result("test", *spec.pair)
    if not result.translated:
        raise RuntimeError(result.status)


def pull_models(specs: list[ModelSpec],
                loader: Callable[[ModelSpec], None] | None = None
                ) -> list[ModelState]:
    """Download (if needed) and load every model once, downloads allowed
    for this call only. One failure does not stop the others."""
    loader = loader or _load
    states = []
    with override(replace(get_settings(), hf_offline=False)):
        for spec in specs:
            try:
                loader(spec)
                states.append(ModelState(spec, True))
                log.info("model ready: %s (%s)", spec.label, spec.model_id)
            except Exception as e:
                detail = str(e) if isinstance(e, RuntimeError) else type(e).__name__
                states.append(ModelState(spec, False, detail))
                log.warning("model failed: %s (%s): %s", spec.label,
                            spec.model_id, detail)
    return states
