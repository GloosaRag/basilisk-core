"""Query language: one guarded detection per request (TZ C9.5).

fast_langdetect is confident on text it cannot judge: "d20?" comes back
Korean at 0.998, "AC" English at 0.13. A wrong language sends fan-out to
the wrong translation pair and tells the model to answer in it. So a
detection only counts when the text has enough letters, the language's
script matches the text's script, and the score clears a floor; otherwise
the language is unknown (None) — fan-out takes the raw-query path and the
answer prompt falls back to its default.
"""

from __future__ import annotations

import logging
import unicodedata
from collections.abc import Callable

log = logging.getLogger(__name__)

MIN_LETTERS = 3
MIN_CONFIDENCE = 0.5

# Script of the languages the core meets; others are not script-checked.
_SCRIPT = {
    "uk": "CYRILLIC", "ru": "CYRILLIC", "be": "CYRILLIC", "bg": "CYRILLIC",
    "sr": "CYRILLIC", "mk": "CYRILLIC", "kk": "CYRILLIC",
    "en": "LATIN", "de": "LATIN", "fr": "LATIN", "es": "LATIN", "it": "LATIN",
    "pt": "LATIN", "pl": "LATIN", "cs": "LATIN", "nl": "LATIN", "tr": "LATIN",
    "ko": "HANGUL", "ja": "CJK", "zh": "CJK", "ar": "ARABIC", "he": "HEBREW",
    "el": "GREEK",
}

Detector = Callable[[str], tuple[str, float]]


def expected_script(lang: str) -> str | None:
    """Script of a language: an adapter's language_scripts (C7.4), then
    the core's table; None = not script-checked."""
    from .domain import list_adapters

    for adapter in list_adapters():
        if lang in adapter.language_scripts:
            return adapter.language_scripts[lang]
    return _SCRIPT.get(lang)


def _script(ch: str) -> str:
    name = unicodedata.name(ch, "")
    for script in ("CYRILLIC", "LATIN", "HANGUL", "ARABIC", "HEBREW", "GREEK"):
        if name.startswith(script):
            return script
    if name.startswith(("CJK", "HIRAGANA", "KATAKANA")):
        return "CJK"
    return "OTHER"


def text_script(text: str) -> tuple[str | None, int]:
    """(dominant script of the letters, letter count). Pure."""
    counts: dict[str, int] = {}
    for ch in text:
        if ch.isalpha():
            s = _script(ch)
            counts[s] = counts.get(s, 0) + 1
    letters = sum(counts.values())
    if not letters:
        return None, 0
    return max(counts, key=lambda s: counts[s]), letters


def _fast_langdetect(text: str) -> tuple[str, float]:
    from fast_langdetect import LangDetectConfig, detect

    config = LangDetectConfig(max_input_length=None, model="lite")
    best = detect(text, model="lite", k=1, config=config)[0]
    return str(best["lang"]), float(best["score"])


PROBE_TEXT = "Як працює захоплення в бою?"


def probe(detector: Detector | None = None) -> None:
    """Raise unless the detector names a language for a plain sentence.

    detect_language() swallows every failure (it must never break a
    query), so a detector that cannot even load — measured: a venv
    upgraded in place lost fasttext-predict's `fasttext` module — looked
    like "language unknown" on every request and silently turned the
    cross-language fan-out off. Warm-up calls this to make it visible.
    """
    lang, _ = (detector or _fast_langdetect)(PROBE_TEXT)
    if not lang:
        raise RuntimeError("language detector returned no language")


def detect_language(text: str, detector: Detector | None = None) -> str | None:
    """ISO code of `text`, or None when it cannot be trusted. Never raises."""
    if not text or not text.strip():
        return None
    script, letters = text_script(text)
    if letters < MIN_LETTERS:
        return None
    try:
        lang, score = (detector or _fast_langdetect)(text)
    except Exception as e:
        log.warning("language detection failed (%s)", type(e).__name__)
        return None
    lang = (lang or "").strip().lower()
    if not lang or score < MIN_CONFIDENCE:
        return None
    expected = expected_script(lang)
    if expected is not None and expected != script:
        return None
    return lang
