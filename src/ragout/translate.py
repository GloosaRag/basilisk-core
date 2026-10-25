"""Step 2.5 -- Translator: query text -> source-language text for RETRIEVAL.

Pure translate(text, src, tgt) behind a small Translator interface.

Backends:
  1) Direct MarianMT (Helsinki-NLP, on HF Hub) -- direct word-by-word model,
     no English pivot. Model files are ~70-80MB per direction, cached after
     first load, work locally on CPU Apple Silicon. Quality for our game terms
     (pidklasy<->podklassy, zhrets<->zhrets) is markedly better than any pivot.
  2) Fallback -- if the model cannot be loaded or the language pair is not
     in the predefined set, return the original text unchanged. This is not
     a "translation failure" that breaks retrieval; it simply means the query
     stays in its original language for the multilingual encoder to handle.

Scope: RETRIEVAL paths only. Never applied to the Jev gate or the answer
prompt -- judges and generators need the raw query.

Index-time pre-warm: ensure_translation_packs() in index.py triggers the
first model load per fan-out pair during build_index(), so the user never
waits on a cold download at query time. Pre-warm never raises -- any failure
means "fall back to raw query".
"""

from __future__ import annotations

import logging
from typing import Protocol, Callable

from ._cache import KeyedCache
from .settings import get_settings

log = logging.getLogger(__name__)

# -- Direct MarianMT models --------------------------------------------------------

# Model IDs for every ordered pair we care about: all fan-out directions
# between the query languages (uk/ru/en) and the corpus languages found in
# loaded books. Driven by the adapters' query_languages + LangMap -- a newly indexed
# book in any of these languages is covered with zero code changes; only
# a language outside this set needs a new entry here.
# These are pure Helsinki-NLP MarianMT models with a direct word-by-word
# dictionary -- no English pivot involved.
_MARIANMT_MODELS: dict[tuple[str, str], str] = {
    ("uk", "ru"): "Helsinki-NLP/opus-mt-uk-ru",
    ("ru", "uk"): "Helsinki-NLP/opus-mt-ru-uk",
    ("en", "ru"): "Helsinki-NLP/opus-mt-en-ru",
    ("ru", "en"): "Helsinki-NLP/opus-mt-ru-en",
    ("en", "uk"): "Helsinki-NLP/opus-mt-en-uk",
    ("uk", "en"): "Helsinki-NLP/opus-mt-uk-en",
}

# The language set this map covers (same-lang pairs need no model).
_SUPPORTED_LANGS = frozenset(
    {lang for pair in _MARIANMT_MODELS for lang in pair})

# Per-pair caches: (tokenizer, model) after first load, or None if the pair
# is not supported (fallback path kicks in). Single flight per pair: two
# cold requests load a ~300 MB model once, not twice.
_marianmt_cache: KeyedCache[tuple[str, str], tuple | None] = KeyedCache()


def _normalize_code(code: str | None) -> str:
    """Lowercase ISO code; empty/invalid -> ''. Pure."""
    if not code or not isinstance(code, str):
        return ""
    return code.strip().lower()


def _load_marianmt(src: str, tgt: str):
    """Load and cache the MarianMT model for src->tgt.

    Returns (tokenizer, model) on success, or None if the pair is not
    in the predefined map (which means the fallback path is used).

    Cache-only while Settings.hf_offline (default): an uncached pair
    lands in the except branch below and the query falls back to the raw
    text (fail-safe). Downloads need RAGOUT_HF_OFFLINE=0 (explicit
    `models pull` step: task C7.1).
    """
    model_id = _MARIANMT_MODELS.get((src, tgt))
    if model_id is None:
        return _marianmt_cache.get_or_create((src, tgt), lambda: None)

    def load():
        from transformers import MarianMTModel, MarianTokenizer

        local_only = get_settings().hf_offline
        tokenizer = MarianTokenizer.from_pretrained(
            model_id, local_files_only=local_only)
        model = MarianMTModel.from_pretrained(
            model_id, local_files_only=local_only)
        return (tokenizer, model)

    try:
        return _marianmt_cache.get_or_create((src, tgt), load)
    except Exception as exc:
        log.warning("MarianMT load failed for %s->%s: %s", src, tgt,
                    type(exc).__name__)
        # Transient failure (download/model error): the cache keeps
        # nothing, so the next call retries the load. Only unsupported
        # pairs (model_id is None above) are cached as None.
        return None


def _marianmt_translate(text: str, src: str, tgt: str) -> str | None:
    """Translate with the cached MarianMT model.

    Returns the translated text, or None if the model could not be loaded
    / the pair is unsupported (which triggers the fallback).
    """
    cache = _load_marianmt(src, tgt)
    if cache is None:
        return None  # fallback: raw query

    tokenizer, model = cache
    try:
        import torch

        tokens = tokenizer(text, return_tensors="pt", padding=True,
                           truncation=True, max_length=128)
        with torch.no_grad():
            translated = model.generate(**tokens)
        out = tokenizer.decode(translated[0], skip_special_tokens=True)
        return out if out else None
    except Exception as exc:
        log.warning("MarianMT translate failed for %s->%s: %s", src, tgt, exc)
        return None


# -- Public translate function -----------------------------------------------------

TranslateFn = Callable[[str, str, str], str]


def translate(text: str, src: str, tgt: str,
              backend: TranslateFn | None = None) -> str:
    """Translate text from src to tgt language (ISO codes, e.g. "uk"->"ru").

    Order:
      1) Explicit backend when injected (tests, special configs).
      2) Direct MarianMT (Helsinki-NLP, no pivot) -- cached per pair.
      3) Fallback -- the original text is returned unchanged. The query keeps
         its original language for the multilingual encoder; no exception
         is raised.

    Fail-safe: empty text, identical languages, unknown codes, or any
    unexpected error returns the original text unchanged. Needs
    transformers+torch for the MarianMT path (hard deps, see
    pyproject.toml); the backend parameter stays injectable for tests.
    """
    if not text:
        return text
    src_code, tgt_code = _normalize_code(src), _normalize_code(tgt)
    if not src_code or not tgt_code or src_code == tgt_code:
        return text

    # Step 1: injected backend (dependency injection for tests).
    if backend is not None:
        try:
            out = backend(text, src_code, tgt_code)
        except Exception:
            return text
        return out if out else text

    # Step 2: Direct MarianMT
    mar_result = _marianmt_translate(text, src_code, tgt_code)
    if mar_result is not None:
        return mar_result

    # Step 3: Fallback -- keep the original query
    # This is not an error; it simply means the query stays in its original
    # language for the multilingual encoder (e5-small) to handle.
    return text


# -- Protocol + injected backend ---------------------------------------------------

class Translator(Protocol):
    """Small interface: anything mapping text from a src to a tgt language."""

    def translate(self, text: str, src: str, tgt: str) -> str: ...


def create_translator(backend: TranslateFn | None = None) -> Translator:
    """Build the Translator interface.

    Default uses the module-level translate() which employs direct MarianMT
    models (uk<->ru). Pass a custom backend if you need completely different
    behaviour (e.g. testing).
    """

    class _MarianMTTranslator:
        """Concrete implementation of the Translator protocol."""

        def __init__(self, backend: TranslateFn | None = None) -> None:
            self._backend = backend

        def translate(self, text: str, src: str, tgt: str) -> str:
            return translate(text, src, tgt, backend=self._backend)

    return _MarianMTTranslator(backend)
