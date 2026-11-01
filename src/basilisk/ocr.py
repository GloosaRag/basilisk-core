"""OCR seam: line contract, engine protocol, per-page routing, frame mapping.

The optional engine (rapidocr + onnxruntime) stays behind this seam: nothing
here imports it, so a core install without the ``ocr`` extra never pays for
onnx/opencv/numpy. ``ocr_available()`` only asks importlib whether the
package is installed.

Coordinates: an engine sees a raster of the DISPLAYED page — pymupdf's
``page.get_pixmap()`` already applies rotation and crop, so image pixels and
``page.rect`` differ only by the x/y scale factors. ``ocr_lines_to_blocks``
undoes exactly that, producing the ``pdf_points_top_left`` frame that
``PageBlock``, ``page_chunks`` and the client use (y grows down).
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from .settings import Settings

log = logging.getLogger(__name__)

# Provenance written beside every OCR chunk (P02.M02.S02.T02). The quality
# thresholds are the ingest policy the index manifest pins, so a different
# profile produces a new index revision.
OCR_ENGINE = "rapidocr"
OCR_LANG = "eslav"
OCR_LOW_SCORE = 0.60
OCR_LOW_MEAN = 0.75
OCR_HIGH_MEAN = 0.85
OCR_LOW_SHARE = 0.20
OCR_HIGH_LOW_SHARE = 0.05
OCR_MIN_CHARS = 40

Point = tuple[float, float]
BBox = tuple[float, float, float, float]
Quad = tuple[Point, Point, Point, Point]
# Engines hand back either an axis-aligned rect or the detector's 4-point
# line quad (rapidocr's res.boxes), both in source-image pixels.
OcrBox = BBox | Quad


class OcrError(RuntimeError):
    """An OCR failure the ingest job can degrade from (fail-safe)."""


class OcrUnavailable(OcrError):
    """The optional OCR package or its models are not installed."""


class OcrTimeout(OcrError):
    """The OCR child did not answer within the page deadline."""


class OcrBudgetExceeded(OcrError):
    """The document needs more OCR pages than its configured budget."""


@dataclass(frozen=True)
class OcrLine:
    """One recognized line, in SOURCE-IMAGE pixels (top-left, y down)."""

    text: str
    bbox: OcrBox
    confidence: float | None = None


@dataclass(frozen=True)
class OcrQuality:
    """Quality of one OCR page, derived from the engine's line scores.

    ``confidence``/``quality`` are None when the engine reported no scores:
    an unknown confidence is never invented.
    """

    confidence: float | None
    quality: Literal["high", "medium", "low"] | None
    lines: int


class OcrEngine(Protocol):
    """Injected engine seam; one instance per document, reused per page.

    An engine may also expose ``engine_info: tuple[str, str] | None``
    (name, version); it is optional and read with getattr.
    """

    def recognize(self, frame: bytes) -> list[OcrLine]:
        """OCR one encoded page image (PNG bytes)."""
        ...

    def close(self) -> None:
        """Release the child process and its models."""
        ...


def ocr_available() -> bool:
    """Whether the optional rapidocr package is installed. Pure.

    Uses find_spec only: importing rapidocr would pull onnxruntime, cv2 and
    numpy into every core process. A broken/incomplete install fails safe.
    """
    try:
        return importlib.util.find_spec("rapidocr") is not None
    except (ImportError, ValueError):
        return False


def ocr_engine_version() -> str | None:
    """Installed rapidocr version, or None when it is not installed. Pure.

    importlib.metadata never imports the package, so onnxruntime and cv2 stay
    out of the core process.
    """
    try:
        return importlib.metadata.version("rapidocr")
    except Exception:
        return None


def ocr_quality(lines: Iterable[OcrLine], text: str) -> OcrQuality:
    """Quality of one OCR page from its line scores and text. Pure.

    Only scored lines take part. ``confidence`` is the score mean weighted by
    line length (unweighted when every text is empty); ``low_share`` is the
    share of scored lines below OCR_LOW_SCORE. No scores at all means no
    confidence and no quality: it is never invented.
    """
    line_list = list(lines)
    count = sum(1 for line in line_list if line.text.strip())
    scored = [line for line in line_list if line.confidence is not None]
    if not scored:
        return OcrQuality(confidence=None, quality=None, lines=count)
    weights = [len(line.text) for line in scored]
    total = sum(weights)
    scores = [line.confidence for line in scored
              if line.confidence is not None]
    mean = (sum(s * w for s, w in zip(scores, weights, strict=True)) / total
            if total else sum(scores) / len(scores))
    confidence = round(mean, 4)
    low_share = sum(score < OCR_LOW_SCORE for score in scores) / len(scores)
    if (mean < OCR_LOW_MEAN or low_share > OCR_LOW_SHARE
            or len(text.strip()) < OCR_MIN_CHARS):
        quality: Literal["high", "medium", "low"] = "low"
    elif mean >= OCR_HIGH_MEAN and low_share <= OCR_HIGH_LOW_SHARE:
        quality = "high"
    else:
        quality = "medium"
    return OcrQuality(confidence=confidence, quality=quality, lines=count)


def build_default_ocr_engine(settings: Settings) -> OcrEngine | None:
    """The sandbox engine for this process, or None when OCR is off/absent.

    Imported lazily: ocr_sandbox imports this module, so a top-level import
    would cycle. Neither side loads rapidocr/onnxruntime/cv2; only the
    sandbox child does, after it has cut its network and file writes.
    """
    if not settings.ocr_enabled or not ocr_available():
        return None
    try:
        from .ocr_sandbox import SandboxOcrEngine

        return SandboxOcrEngine(
            model_dir=None if settings.ocr_model_dir is None
            else str(settings.ocr_model_dir),
            threads=settings.ocr_threads,
            page_timeout_s=settings.ocr_page_timeout_s,
            cpu_s=settings.ocr_cpu_s,
            memory_mb=settings.ocr_memory_mb,
        )
    except Exception as e:  # an unsupported OS or a broken sandbox install
        log.warning("OCR engine unavailable (%s); text-only ingest",
                    type(e).__name__)
        return None


def _bounds(box: OcrBox) -> BBox:
    """Axis-aligned (x0, y0, x1, y1) of a rect or a 4-point quad. Pure."""
    if not box:
        raise ValueError("empty OCR bbox")
    if isinstance(box[0], (int, float)):
        x0, y0, x1, y1 = box
        return x0, y0, x1, y1
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def ocr_lines_to_blocks(
        lines: Iterable[OcrLine],
        pixel_size: tuple[float, float],
        page_size: tuple[float, float],
) -> list[tuple[str, BBox]]:
    """Map OCR lines to (text, bbox) pairs in PDF points on the page. Pure.

    ``pixel_size`` is the raster the engine saw and ``page_size`` is
    ``page.rect`` (width, height); x and y scale independently because DPI
    rounding rarely keeps the raster's exact aspect. Rotation is already
    baked into the raster, so no rotation matrix is needed here. Output is
    ready for ``PageBlock`` and uses BBOX_CONVENTION='pdf_points_top_left'.
    """
    px_w, px_h = pixel_size
    if px_w <= 0 or px_h <= 0:
        raise ValueError(f"pixel_size must be positive, got {pixel_size}")
    sx, sy = page_size[0] / px_w, page_size[1] / px_h
    out: list[tuple[str, BBox]] = []
    for line in lines:
        if not line.text.strip():
            continue
        x0, y0, x1, y1 = _bounds(line.bbox)
        out.append((line.text, (x0 * sx, y0 * sy, x1 * sx, y1 * sy)))
    return out
