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
import sys
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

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



def model_for(src: str, tgt: str) -> str | None:
    """MarianMT model id for src->tgt: an adapter's translation_models
    first (C7.4), then the core's set above; None = no direct model."""
    from .domain import list_adapters

    for adapter in list_adapters():
        model_id = adapter.translation_models.get((src, tgt))
        if model_id:
            return model_id
    return _MARIANMT_MODELS.get((src, tgt))

# Per-pair caches: (tokenizer, model) after first load, or None if the pair
# is not supported (fallback path kicks in). Single flight per pair: two
# cold requests load a ~300 MB model once, not twice. Beams, int8 and
# threads are read from Settings at the first load of a pair.
_marianmt_cache: KeyedCache[tuple[str, str], tuple | None] = KeyedCache()

# MarianMT was trained on <= 512 tokens, but quality and latency fall off
# long before: queries are cut at 128 tokens (with a warning, C7.3).
MAX_INPUT_TOKENS = 128

# Negative cache (C7.3): a load that failed SLOWLY (network timeout,
# broken weights) is not retried for LOAD_RETRY_S, so every query does not
# pay it again. A fast failure (offline cache miss, ~1 ms) is retried at
# once, so `basilisk models pull` is picked up without waiting.
LOAD_RETRY_S = 60.0
SLOW_FAILURE_S = 0.25
_failed_at: dict[tuple[str, str], float] = {}
_failed_lock = threading.Lock()

# Translations of the same (text, src, tgt, beams, int8): regenerate and
# retries of one question translate once. Only "translated" results.
_results: KeyedCache[tuple,
                     TranslationResult] = KeyedCache(maxsize=1024)
_cache_stats = {"hits": 0, "misses": 0}


def _normalize_code(code: str | None) -> str:
    """Lowercase ISO code; empty/invalid -> ''. Pure."""
    if not code or not isinstance(code, str):
        return ""
    return code.strip().lower()


def _local_snapshot(model_id: str) -> str:
    """Path of the cached model snapshot; raises if it is not cached.

    Offline loads go through the directory, not the hub id: given a hub id,
    transformers (5.x) starts a background safetensors auto-conversion
    that calls the Hugging Face API even with local_files_only=True
    (observed: 5 requests per MarianMT pair). A local directory never
    touches the hub.
    """
    from huggingface_hub import snapshot_download

    return str(snapshot_download(model_id, local_files_only=True))


def _load_marianmt(src: str, tgt: str):
    """Load and cache the MarianMT model for src->tgt.

    Returns (tokenizer, model) on success, or None if the pair is not
    in the predefined map (which means the fallback path is used).

    Cache-only while Settings.hf_offline (default): an uncached pair
    lands in the except branch below and the query falls back to the raw
    text (fail-safe). Downloads need BASILISK_HF_OFFLINE=0 (explicit
    `models pull` step: task C7.1).
    """
    model_id = model_for(src, tgt)
    if model_id is None:
        return _marianmt_cache.get_or_create((src, tgt), lambda: None)
    pair = (src, tgt)
    if pair not in _marianmt_cache and _retry_wait(pair) > 0:
        return None

    def load():
        from transformers import MarianMTModel, MarianTokenizer

        settings = get_settings()
        local_only = settings.hf_offline
        source = _local_snapshot(model_id) if local_only else model_id
        tokenizer = MarianTokenizer.from_pretrained(
            source, local_files_only=local_only)
        model = MarianMTModel.from_pretrained(
            source, local_files_only=local_only)
        _apply_threads(settings.torch_threads)
        if settings.translate_int8:
            model = _quantize(model, f"{src}->{tgt}")
        return (tokenizer, model)

    started = time.monotonic()
    try:
        return _marianmt_cache.get_or_create(pair, load)
    except Exception as exc:
        elapsed = time.monotonic() - started
        log.warning("MarianMT load failed for %s->%s: %s (%.2fs)", src, tgt,
                    type(exc).__name__, elapsed)
        # The model cache keeps nothing; only a slow failure is remembered
        # (negative cache). Unsupported pairs are cached as None above.
        if elapsed >= SLOW_FAILURE_S:
            with _failed_lock:
                _failed_at[pair] = time.monotonic()
        return None


def _retry_wait(pair: tuple[str, str]) -> float:
    """Seconds until a slowly failed pair may load again (0 = now)."""
    with _failed_lock:
        at = _failed_at.get(pair)
        if at is None:
            return 0.0
        wait = at + LOAD_RETRY_S - time.monotonic()
        if wait <= 0:
            del _failed_at[pair]
            return 0.0
        return wait


_threads_set: int | None = None


def _apply_threads(n: int | None) -> None:
    """torch intra-op threads (BASILISK_TORCH_THREADS), once per process.

    torch defaults to every core; a server with several workers then
    oversubscribes the CPU. None leaves torch's default.
    """
    global _threads_set
    if n is None or _threads_set == n:
        return
    import torch

    torch.set_num_threads(n)
    _threads_set = n


def _quantize(model, label: str):
    """Dynamic int8 quantization of the Linear layers (BASILISK_TRANSLATE_INT8).

    Fail-safe: no quantized engine on this CPU -> the fp32 model, warned.
    Only a real torch module is touched; torch is already loaded by
    transformers then (importing it here for a stand-in model is wasted
    seconds, and crashed the interpreter under the test fakes).
    """
    torch = sys.modules.get("torch")
    if torch is None or not isinstance(model, torch.nn.Module):
        return model
    try:
        engines = torch.backends.quantized.supported_engines
        engine = next(e for e in ("x86", "fbgemm", "qnnpack") if e in engines)
        torch.backends.quantized.engine = engine
        # The deprecation warnings are known (KNOWN_ISSUES #15): once per
        # load, they only add noise to the server log.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            warnings.simplefilter("ignore", category=DeprecationWarning)
            return torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8)
    except Exception as exc:
        log.warning("int8 quantization failed for %s, using fp32: %s",
                    label, type(exc).__name__)
        return model


TranslationStatus = Literal[
    "translated",         # model (or injected backend) produced new text
    "unchanged",          # nothing to do: empty text, same or invalid langs
    "unsupported_pair",   # no direct model for src->tgt (no pivoting)
    "model_unavailable",  # model not cached / failed to load (offline?)
    "failed",             # model or backend raised / returned nothing
]


@dataclass(frozen=True)
class TranslationResult:
    """Translated text plus why — callers that only need text use
    translate(); diagnostics and pre-warm need the status (TZ C7.1): a
    raw-text fallback looks exactly like success otherwise."""

    text: str
    status: TranslationStatus
    truncated: bool = False  # input was cut at MAX_INPUT_TOKENS

    @property
    def translated(self) -> bool:
        return self.status == "translated"


TranslateFn = Callable[[str, str, str], str]


def translate_result(text: str, src: str, tgt: str,
                     backend: TranslateFn | None = None, *,
                     glossary_key: str | None = None) -> TranslationResult:
    """translate() with its outcome. Never raises; on any non-"translated"
    status the text is the original (the multilingual encoder still
    retrieves on it)."""
    if not text:
        return TranslationResult(text, "unchanged")
    src_code, tgt_code = _normalize_code(src), _normalize_code(tgt)
    if not src_code or not tgt_code or src_code == tgt_code:
        return TranslationResult(text, "unchanged")

    # Injected backend (tests, special configs) replaces the models.
    if backend is not None:
        try:
            out = backend(text, src_code, tgt_code)
        except Exception:
            return TranslationResult(text, "failed")
        return (TranslationResult(out, "translated") if out
                else TranslationResult(text, "failed"))

    # Direct MarianMT, no pivot.
    if model_for(src_code, tgt_code) is None:
        return TranslationResult(text, "unsupported_pair")
    cache = _load_marianmt(src_code, tgt_code)
    if cache is None:
        return TranslationResult(text, "model_unavailable")
    tokenizer, model = cache
    settings = get_settings()
    key = (text, src_code, tgt_code, settings.translate_beams,
           settings.translate_int8, glossary_key)
    hit = _results.get(key)
    _cache_stats["hits" if hit is not None else "misses"] += 1
    if hit is not None:
        return hit
    try:
        import torch

        n_in = len(tokenizer(text)["input_ids"])
        truncated = n_in > MAX_INPUT_TOKENS
        if truncated:
            # Lengths only: the query text never goes to the log.
            log.warning("MarianMT %s->%s: query is %d tokens, translating "
                        "the first %d", src_code, tgt_code, n_in,
                        MAX_INPUT_TOKENS)
        tokens = tokenizer(text, return_tensors="pt", padding=True,
                           truncation=True, max_length=MAX_INPUT_TOKENS)
        # max_length, not max_new_tokens: for this encoder-decoder model it
        # IS the output length, and setting both made transformers warn on
        # every call (the model config carries max_length=512).
        gen: dict[str, int] = {"max_length": _max_output_tokens(n_in)}
        if settings.translate_beams is not None:
            gen["num_beams"] = settings.translate_beams
        with torch.no_grad():
            translated = model.generate(**tokens, **gen)
        out = tokenizer.decode(translated[0], skip_special_tokens=True)
    except Exception as exc:
        log.warning("MarianMT translate failed for %s->%s: %s",
                    src_code, tgt_code, type(exc).__name__)
        return TranslationResult(text, "failed")
    if not out:
        return TranslationResult(text, "failed")
    result = TranslationResult(out, "translated", truncated)
    _results.put(key, result)
    return result


def _max_output_tokens(n_in: int) -> int:
    """Output cap. Pure. A translation is about as long as its source;
    the model's own cap (512) let a degenerate repeat loop run for seconds.
    """
    return 2 * min(n_in, MAX_INPUT_TOKENS) + 16


@dataclass(frozen=True)
class ServiceStatus:
    """What the translation service holds now (diagnostics, C7.3/C10.2)."""

    loaded: tuple[str, ...]  # "src->tgt" with a model in memory
    retry_in: dict[str, float]  # slowly failed pair -> seconds to retry
    cached_results: int
    cache_hits: int
    cache_misses: int
    beams: int | None  # None: the model's generation config
    int8: bool
    threads: int | None


def service_status() -> ServiceStatus:
    """Snapshot for diagnostics; loads nothing."""
    settings = get_settings()
    loaded = tuple(f"{a}->{b}" for a, b in _marianmt_cache.snapshot_keys()
                   if model_for(a, b) is not None)
    with _failed_lock:
        pairs = list(_failed_at)
    retry = {f"{a}->{b}": round(w, 1) for a, b in pairs
             if (w := _retry_wait((a, b))) > 0}
    return ServiceStatus(
        loaded=loaded, retry_in=retry, cached_results=len(_results),
        cache_hits=_cache_stats["hits"], cache_misses=_cache_stats["misses"],
        beams=settings.translate_beams, int8=settings.translate_int8,
        threads=settings.torch_threads)


def reset() -> None:
    """Drop loaded models, cached translations and failure marks (tests)."""
    _marianmt_cache.clear()
    _results.clear()
    with _failed_lock:
        _failed_at.clear()
    _cache_stats.update(hits=0, misses=0)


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
    unexpected error returns the original text unchanged. The outcome is
    available from translate_result().
    """
    return translate_result(text, src, tgt, backend).text


# -- Protocol + injected backend ---------------------------------------------------

class Translator(Protocol):
    """Small interface: anything mapping text from a src to a tgt language."""

    def translate(self, text: str, src: str, tgt: str) -> str: ...


def create_translator(backend: TranslateFn | None = None, *,
                      glossary_key: str | None = None) -> Translator:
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
            result = translate_result(text, src, tgt, backend=self._backend,
                                      glossary_key=glossary_key)
            if glossary_key and src != tgt and result.status not in {
                    "translated", "unchanged"}:
                from . import diagnostics

                diagnostics.degrade("translate")
                # The segmented glossary caller must fall back to the
                # complete original query, not assemble partially replaced
                # prose after a model failure.
                raise ValueError("glossary translation unavailable")
            return result.text

    return _MarianMTTranslator(backend)
