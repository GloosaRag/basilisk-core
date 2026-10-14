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

log = logging.getLogger(__name__)

# -- Direct MarianMT models --------------------------------------------------------

# Model IDs for the two language pairs we care about.
# These are pure Helsinki-NLP MarianMT models with a direct word-by-word
# dictionary -- no English pivot involved.
_MARIANMT_MODELS: dict[tuple[str, str], str] = {
    ("uk", "ru"): "Helsinki-NLP/opus-mt-uk-ru",
    ("ru", "uk"): "Helsinki-NLP/opus-mt-ru-uk",
}

# Per-pair caches: (tokenizer, model) after first load, or None if the pair
# is not supported (fallback path kicks in).
_marianmt_cache: dict[tuple[str, str], tuple | None] = {}


def _normalize_code(code: str | None) -> str:
    """Lowercase ISO code; empty/invalid -> ''. Pure."""
    if not code or not isinstance(code, str):
        return ""
    return code.strip().lower()


_UK_MARKERS = frozenset("іїєґІЇЄҐ")
_RU_MARKERS = frozenset("ыэъёЫЭЪЁ")


def _has_cyrillic(text: str) -> bool:
    """Any Cyrillic codepoint (either language). Pure."""
    return any("\u0400" <= ch <= "\u04FF" for ch in text)


def _has_latin(text: str) -> bool:
    """Any ASCII letter. Pure."""
    return any("a" <= ch <= "z" or "A" <= ch <= "Z" for ch in text)


def guess_lang_by_script(text: str) -> str | None:
    """Script heuristic: 'uk' / 'ru' / 'en' / None. Pure, zero deps.

    Safety net when the statistical detector is unavailable (e.g. broken
    numpy/fasttext combo) or unsure on short queries. Cyrillic markers
    decide uk vs ru (Ukrainian markers win on contact -- a RU text never
    contains i/ji/je/ge); marker-less Latin-only text is 'en' (this corpus
    is en/uk/ru, and fan-out treats unknown English pairs as raw-query
    search, so a wrong 'en' is harmless); anything else is None and the
    caller keeps today's raw path.
    """
    if not text or not isinstance(text, str):
        return None
    chars = set(text)
    if chars & _UK_MARKERS:
        return "uk"
    if chars & _RU_MARKERS:
        return "ru"
    if not _has_cyrillic(text) and _has_latin(text):
        return "en"
    return None


def _load_marianmt(src: str, tgt: str):
    """Load and cache the MarianMT model for src->tgt.

    Returns (tokenizer, model) on success, or None if the pair is not
    in the predefined map (which means the fallback path is used).

    Auto-download: local_files_only=False overrides the offline-first
    HF_HUB_OFFLINE=1 default from index.py -- translation models are an
    explicit user-facing download (pre-warmed at index time), unlike the
    embedding model which must fail loudly when absent. Any download
    failure still lands in the except branch below (fail-safe).
    """
    pair = (src, tgt)
    if pair in _marianmt_cache:
        return _marianmt_cache[pair]

    model_id = _MARIANMT_MODELS.get((src, tgt))
    if model_id is None:
        _marianmt_cache[pair] = None
        return None

    try:
        from transformers import MarianMTModel, MarianTokenizer

        tokenizer = MarianTokenizer.from_pretrained(
            model_id, local_files_only=False)
        model = MarianMTModel.from_pretrained(
            model_id, local_files_only=False)
        cache_entry = (tokenizer, model)
        _marianmt_cache[pair] = cache_entry
        return cache_entry
    except Exception as exc:
        log.warning("MarianMT load failed for %s->%s: %s", src, tgt, exc)
        _marianmt_cache[pair] = None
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
    unexpected error returns the original text unchanged. Zero optional
    dependencies.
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
