"""Step 2 — Ingest: PDF -> clean chunks -> JSONL.

parse_pdf(): Jev matter scan of boundary pages (rule-based fallback
without a key) -> page loop ->
clean_page_blocks() -> short-page filter (<100 chars) -> chunk_text() ->
dicts with {text, system, sourcebook, page (0-based PDF index), page_type}.
Result: data/processed/<book>.jsonl, one dict per line.
chunk_text(): heading-gluing pre-pass (_glue_headings) +
RecursiveCharacterTextSplitter (800/120, separators
\\n\\n -> \\n -> space -> char).
Running headers/footers are stripped: running_line_keys() finds blocks in
the page margins that repeat (digits ignored) across the book.
Hyphens: real compound hyphens survive line breaks (hyphen_vocab()).
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from . import cancel
from .domain import DomainAdapter, TextProfile, UnitPattern, resolve_adapter
from .ocr import (
    OCR_ENGINE,
    OCR_LANG,
    OcrBudgetExceeded,
    OcrEngine,
    OcrError,
    OcrQuality,
    OcrUnavailable,
    ocr_engine_version,
    ocr_lines_to_blocks,
    ocr_quality,
)
from .rulesets import RulesetRef
from .screening import screen_text, screening_metadata

log = logging.getLogger(__name__)

# Hyphen class: ASCII '-', soft hyphen \xad, unicode \u2010 \u2011.
_HYPHENS = "-\xad\u2010\u2011"
_VISIBLE_HYPHENS = "-\u2010\u2011"
# word + hyphen run + optional whitespace; the right word is a lookahead so
# chains ("hand-to-mouth") match link by link.
# D&D's measured entry/list conventions; adapters override (C4.9).
_DEFAULT_PROFILE = TextProfile()
_HYPHEN_RUN = re.compile(r"(\w+)([" + _HYPHENS + r"]+)(\s*)(?=(\w+))")
# Running header/footer detection: the band at the top/bottom of the page and
# the share of pages a block must repeat on. SRD 5.1: footer at y 750/792
# on 401 of 403 pages. Body-repeats ('Actions', 'STR DEX ...' in stat blocks)
# sit outside the band, so they are never touched.
RUNNING_MARGIN = 0.08
RUNNING_MIN_SHARE = 0.1
RUNNING_MIN_PAGES = 3
# Rule-based matter scan (fallback when the Jev scan is unavailable, e.g. no
# TYPESAFE_API_KEY). Conservative: Content unless the evidence is strong.
MATTER_FALLBACK_CAP = 10  # pages per end, same bound as decide.MATTER_SCAN_CAP
# Chunk schema written by parse_pdf: 2 added chunk_id, doc_id, doc_sha256,
# page_index, page_label, char_start/end and bbox to the v1 fields (text,
# system, sourcebook, page, page_type); 3 adds provenance: section_path
# (metadata only), bbox_convention, source_version, parser_version,
# chunker_version and edition. Earlier fields keep their meaning.
CHUNK_SCHEMA = 3
# bbox rects are PDF points on the DISPLAYED page — the frame page.rect
# describes: origin top-left, y grows down, after rotation and crop.
BBOX_CONVENTION = "pdf_points_top_left"
PARSER_VERSION = f"pymupdf-{pymupdf.VersionBind}"
# Block parsers behind the parser port (P02.M01.S02.T01): PyMuPDF is the
# default; Docling (the `docling` extra) only when asked for, by measured
# quality (docs/reports/parser-docling-vs-pymupdf.md), never automatically.
PARSERS = ("pymupdf", "docling")
DEFAULT_PARSER = "pymupdf"
# Chunker defaults: RecursiveCharacterTextSplitter over clean page text.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def chunker_version(size: int = CHUNK_SIZE,
                    overlap: int = CHUNK_OVERLAP) -> str:
    """Version string of the chunker settings (chunks + index manifest). Pure."""
    return f"chars-{size}-{overlap}"


_LEGAL_MAX_CHARS = 2500  # a real rules page that cites a license is long
_PAGE_REF_LINE = re.compile(r"(?:\.{2,}|\s)\d{1,4}\s*$")
_INDEX_LINE = re.compile(r"^\S.{0,60},\s*\d{1,4}(?:\s*[,\u2013-]\s*\d{1,4})*\s*$")


def clean_block(raw_block: str,
                keep_hyphen: Callable[[str, str], bool] | None = None,
                profile: TextProfile | None = None) -> str:
    """Clean ONE block (a paragraph or a heading).

    FLOW: raw block -> clean paragraph.
    A lone \\n may remain ONLY between bullets of a list;
    paragraph boundaries are produced by clean_page_blocks via \\n\\n.
    - Important: normalize invisible separators FIRST, and ONLY THEN join
      \\n — otherwise spaces between words are lost.
    keep_hyphen(left, right): whether a lone ASCII '-' at a line break is a
    real compound hyphen (see hyphen_vocab); None -> glue, as before.
    """
    # 0. Гасимо невидиме сміття верстки першим (доведене: SRD \t\r\xa0,
    #    RU-книга \u202f \u200b \xad \ufeff; теоретичний запас того ж класу):
    #    - переноси: \r\n, \r, юнікодні \u2028 \u2029 -> '\n' (межі мусять жити)
    #    - "пробіли": \t \xa0 \u202f \u2000-\u200a \u205f \u3000 -> ' '
    #      (\u2000-\u200a дає InDesign; \u202f бачили на кожному слові RU-книги)
    #    - невидимий клей: \u200b \u200c \u200d \ufeff -> '' (стерти)
    #    - C0-контроли (\x00-\x08 \x0b \x0c \x0e-\x1f \x7f) -> '' (крім \n)
    text = raw_block.replace('\r\n', '\n').replace('\r', '\n')
    text = text.replace('\u2028', '\n').replace('\u2029', '\n')
    text = re.sub(r'[\t\xa0\u2000-\u200a\u202f\u205f\u3000]', ' ', text)
    text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    # 1. Дефіси (_join_hyphen): переносний soft hyphen "обла\xad\nдают" ->
    #    склеїти; справжній дефіс (Word-зв'язка "-\xad‐‑", \u2010, \u2011,
    #    або ASCII '-', який keep_hyphen впізнає) -> один '-', без пробілу.
    text = _HYPHEN_RUN.sub(lambda m: _join_hyphen(m, keep_hyphen), text)
    #    Залишковий \xad всередині рядка (без переносу) — стерти: soft hyphen
    #    рендериться в ніщо, в індексі йому нема чого робити.
    text = text.replace('\xad', '')
    #    Залишок Word-зв'язки без слова зліва ("ft.-‐by", "o’-‐wisp") або в
    #    кінці блока ("90-‐") -> один '-'.
    text = re.sub(r'[\-‐‑]*[‐‑][\-‐‑]*', '-', text)

    # 2. Одиночний \n всередині блока -> пробіл (меж абзаців тут нема,
    #    блок і є один абзац, тому сміливо клеїмо все).
    text = re.sub(r'\n+', ' ', text)

    # 3. Схлопуємо подвійні пробіли.
    text = re.sub(r' +', ' ', text)

    # 4. Буллети — кожен з нового рядка: fitz кладе весь список
    #    одним блоком ("• a • b • c"), розрізаємо на окремі рядки.
    for bullet in (profile or _DEFAULT_PROFILE).bullets:
        mark = re.escape(bullet)
        text = re.sub(rf'\s*{mark}\s*', f'\n{bullet} ', text).strip()
        text = re.sub(rf'^\n{mark} ', f'{bullet} ', text)
    return text.strip()

def _join_hyphen(m: re.Match,
                 keep_hyphen: Callable[[str, str], bool] | None) -> str:
    """Resolve one word + hyphen run + gap. Pure.

    Measured on SRD 5.1: compound hyphens are exported as the run
    '-\\xad\\u2010\\u2011' (1053 runs); stripping only \\xad left '-‐‑'
    junk in 754 chunks and split 'self-‐‑ expression' at line breaks.
    """
    left, run, gap, right = m.group(1), m.group(2), m.group(3), m.group(4)
    visible = any(c in _VISIBLE_HYPHENS for c in run)
    line_break = "\n" in gap
    if not visible:  # soft hyphen(s) only: invisible by definition
        return left if (line_break or not gap) else left + gap
    hard = len(run) > 1 or run != "-"
    if not line_break:
        return left + "-" + gap  # mid-line: normalize the run to one '-'
    if hard or (keep_hyphen is not None and keep_hyphen(left, right)):
        return left + "-"
    return left  # lone ASCII '-' at a break: typesetter hyphenation


def hyphen_vocab(texts: Iterable[str]) -> Callable[[str, str], bool]:
    """keep_hyphen predicate learned from the book itself.

    A pair 'left-right' seen with a hyphen MID-line anywhere in the book is a
    real compound, so the same pair split across a line break keeps its
    hyphen ('resource-\\nconstrained'); unseen pairs glue as before.
    """
    seen: set[str] = set()
    pat = re.compile(r"(\w+)[" + _VISIBLE_HYPHENS + r"][\xad\u2010\u2011]*(\w+)")
    for t in texts:
        for line in t.splitlines():
            for m in pat.finditer(line):
                seen.add(f"{m.group(1)}-{m.group(2)}".lower())
    return lambda left, right: f"{left}-{right}".lower() in seen


def _block_key(text: str) -> str:
    """Digit-insensitive identity of a block ('... 5.1 32' == '... 5.1 33')."""
    return re.sub(r"\d+", "#", clean_block(text)).strip().lower()


def running_line_keys(pages: list[tuple[float, list]],
                      margin: float = RUNNING_MARGIN,
                      min_share: float = RUNNING_MIN_SHARE,
                      min_pages: int = RUNNING_MIN_PAGES) -> frozenset[str]:
    """Keys of running headers/footers (KNOWN_ISSUES.md #1). Pure.

    pages: [(page_height, blocks)] with pymupdf blocks (x0, y0, x1, y1, text, …).
    A block is furniture when it sits in the top/bottom margin band AND its
    digit-normalized text repeats on >= max(min_pages, min_share * n) pages.
    Both conditions: body text never sits in the band, and a one-off line in
    the band (chapter opener) never repeats.
    """
    counts: dict[str, int] = {}
    for height, blocks in pages:
        keys = set()
        for b in blocks:
            if not b[4] or not b[4].strip():
                continue
            if b[3] <= height * margin or b[1] >= height * (1 - margin):
                keys.add(_block_key(b[4]))
        for k in keys:
            if k:
                counts[k] = counts.get(k, 0) + 1
    need = max(min_pages, min_share * len(pages))
    return frozenset(k for k, n in counts.items() if n >= need)


def clean_page_blocks(page, drop_keys: frozenset[str] = frozenset(),
                      keep_hyphen: Callable[[str, str], bool] | None = None
                      ) -> str:
    """Block-based page cleaning v2 (recommended for SRD).

    FLOW: page -> blocks (paragraph boundaries from fitz) -> clean each ->
    join with \\n\\n. Headings ('Divine Health') live in separate
    blocks, so they DON'T merge into body text.

    Digit-only page-number blocks are dropped; so are running headers and
    footers whose key is in drop_keys (from running_line_keys).

    Args:
        page: pymupdf Page.
        drop_keys: running header/footer keys to drop.
        keep_hyphen: compound-hyphen predicate (hyphen_vocab).
    """
    blocks, _ = page_blocks(page, drop_keys, keep_hyphen)
    return '\n\n'.join(b.text for b in blocks)


@dataclass(frozen=True)
class PageBlock:
    """One cleaned text block and where it sits on the displayed page
    (PDF points, top-left origin, y down; after rotation and crop)."""

    text: str
    bbox: tuple[float, float, float, float]


# A digit-only block counts as the printed page number only near the top
# or bottom edge (a table cell "32" mid-page is not one).
_PAGE_NUMBER_EDGE = 0.15


def page_blocks(page, drop_keys: frozenset[str] = frozenset(),
                keep_hyphen: Callable[[str, str], bool] | None = None,
                profile: TextProfile | None = None
                ) -> tuple[list[PageBlock], str | None]:
    """Cleaned blocks of a page (same cleaning as clean_page_blocks) plus
    the printed page number found in a margin block, if any (TZ C4.2).

    Each bbox is in PDF points on the displayed page (top-left origin, y
    down; after rotation and crop), so it lives in page.rect's frame."""
    blocks: list[PageBlock] = []
    printed: tuple[float, str] | None = None
    # Blocks are crop-relative and unrotated; page.rect is the rotated
    # display frame, so the margin math uses the crop box height.
    height = float(page.cropbox.height) or 1.0
    rotation = page.rotation_matrix
    for b in page.get_text('blocks'):
        txt = b[4]
        if not txt or not txt.strip():
            continue
        # Окремий блок-номер сторінки ("32") — сміття без винятків:
        # число як чанк не несе смислу в жодному домені. Але це надрукований
        # номер сторінки — запам'ятовуємо його як мітку.
        if txt.strip().isdigit():
            edge = min(float(b[1]), height - float(b[3])) / height
            if edge <= _PAGE_NUMBER_EDGE and (printed is None or edge < printed[0]):
                printed = (edge, txt.strip())
            continue
        if drop_keys and _block_key(txt) in drop_keys:
            continue
        c = clean_block(txt, keep_hyphen, profile)
        if c:
            # PyMuPDF block coords are unrotated; map them into the displayed
            # page frame that page.rect (and the client) uses.
            rect = pymupdf.Rect(float(b[0]), float(b[1]),
                                float(b[2]), float(b[3])) * rotation
            blocks.append(PageBlock(c, (rect.x0, rect.y0, rect.x1, rect.y1)))
    return blocks, (printed[1] if printed else None)


def page_label(page, printed: str | None) -> str:
    """The page's own number as readers see it (TZ C4.2): the PDF's page
    label if it defines one, else the printed number from a margin block,
    else index + 1. Citations should show this, not the 0-based index."""
    try:
        label = page.get_label()
    except Exception:
        label = ""
    if label:
        return str(label)
    return printed or str(page.number + 1)


def make_chunk_id(doc_id: str, doc_sha256: str, page_index: int,
                  char_start: int, text: str) -> str:
    """Stable chunk id (TZ C5.1). Pure.

    Depends only on the document bytes, the page and the chunk's own
    position and text — re-chunking one page never renames chunks of the
    other pages (the old id used the chunk's ordinal in the whole file).
    """
    digest = hashlib.sha256(
        f"{doc_sha256}\x1f{page_index}\x1f{char_start}\x1f{text}".encode()
    ).hexdigest()[:12]
    return f"{doc_id}-p{page_index}-{digest}"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def block_spans(glued: str, blocks: list[PageBlock]) -> list[tuple[int, int, PageBlock]]:
    """Where each block's text sits in the heading-glued page text. Pure.

    Gluing only rewrites the separators between blocks, so each block is
    found in order; a block that cannot be found is skipped (no bbox).
    """
    spans, cursor = [], 0
    for block in blocks:
        at = glued.find(block.text, cursor)
        if at < 0:
            continue
        spans.append((at, at + len(block.text), block))
        cursor = at + len(block.text)
    return spans


def page_chunks(text: str, blocks: list[PageBlock], *, doc_id: str,
                doc_sha256: str, page_index: int, label: str,
                chunk_size: int, chunk_overlap: int,
                profile: TextProfile | None = None,
                section_path: list[str] | None = None,
                edition: str | None = None,
                parser_version: str = PARSER_VERSION,
                block_labels: list[BlockLabel] | None = None) -> list[dict]:
    """Schema-3 fields for each chunk of one page (text unchanged from
    chunk_text). Offsets are into the heading-glued page text; bbox lists
    the rects of the blocks the chunk overlaps, in PDF points on the
    displayed page (top-left origin, y down; after rotation and crop).
    section_path and edition are metadata only: they never change text or
    offsets."""
    glued = _glue_headings(text, profile)
    # Page-level suspicion survives a directive split across chunk boundaries.
    page_signal = screen_text(glued)
    spans = block_spans(glued, blocks)
    pieces = chunk_text(text, chunk_size, chunk_overlap, profile)
    section = list(section_path or [])
    labels = ({id(b): lab for b, lab in zip(blocks, block_labels, strict=True)}
              if block_labels is not None else {})
    out = []
    for piece, start in zip(pieces, piece_offsets(glued, pieces), strict=True):
        end = start + len(piece)
        # The block holding most of the chunk names it (P02.M01.S02.T02):
        # not the overlap carried in from the unit before, nor the section
        # heading a unit starts under.
        main = max(((min(s1, end) - max(s0, start), b) for s0, s1, b in spans
                    if s0 < end and s1 > start), key=lambda x: x[0],
                   default=(0, None))[1]
        path, unit_type = labels.get(id(main), (section, None))
        out.append({
            "text": piece,
            "schema": CHUNK_SCHEMA,
            "chunk_id": make_chunk_id(doc_id, doc_sha256, page_index, start, piece),
            "doc_id": doc_id,
            "doc_sha256": doc_sha256,
            "page_index": page_index,
            "page_label": label,
            "char_start": start,
            "char_end": end,
            "bbox": [list(b.bbox) for s0, s1, b in spans if s0 < end and s1 > start],
            "section_path": list(path),
            "unit_type": unit_type,
            "bbox_convention": BBOX_CONVENTION,
            "source_version": doc_sha256,
            "parser_version": parser_version,
            "chunker_version": chunker_version(chunk_size, chunk_overlap),
            "edition": edition,
            **screening_metadata(piece, inherited=page_signal),
        })
    return out

class ScannedPdfError(ValueError):
    """The PDF is mostly scans / OCR layers (KNOWN_ISSUES.md #4)."""


# Share of non-blank pages that may be scans/OCR before ingest refuses.
SCANNED_MAX_SHARE = 0.5


def page_text_kind(page) -> str:
    """'text' | 'ocr' | 'image' | 'empty' for one page.

    OCR layers are invisible text (render mode 3, texttrace type 3) drawn
    over a page image — misread words ('OM' for 'DM') that poison
    embeddings. 'image' = pictures but no text layer at all (raw scan).
    """
    spans = page.get_texttrace()
    if not spans:
        return "image" if page.get_images() else "empty"
    chars = sum(len(sp["chars"]) for sp in spans)
    hidden = sum(len(sp["chars"]) for sp in spans if sp["type"] == 3)
    return "ocr" if chars and hidden >= 0.5 * chars else "text"


def scanned_share(kinds: list[str]) -> float:
    """Share of non-empty pages that are 'ocr' or 'image'. Pure."""
    real = [k for k in kinds if k != "empty"]
    if not real:
        return 0.0
    return sum(k in ("ocr", "image") for k in real) / len(real)


def _check_text_layer(doc, allow_scanned: bool) -> float:
    """Refuse mostly-scanned PDFs instead of indexing OCR noise. Returns
    the scanned share (0.0 when unknown) for the caller's warnings.

    Detection itself is fail-safe (unknown -> proceed); only a positive
    detection blocks, and allow_scanned overrides it.
    """
    try:
        kinds = [page_text_kind(doc.load_page(n)) for n in range(len(doc))]
        share = scanned_share(kinds)
    except Exception as e:
        log.warning("text-layer check skipped (%s)", type(e).__name__)
        return 0.0
    if share > SCANNED_MAX_SHARE and not allow_scanned:
        raise ScannedPdfError(
            f"{share:.0%} of pages are scans/OCR layers; OCR text poisons "
            "retrieval (KNOWN_ISSUES.md #4). Use a native-digital PDF, or "
            "pass allow_scanned=True (--allow-scanned) to ingest anyway.")
    if share:
        log.warning("%.0f%% of pages are scans/OCR layers (indexed anyway)",
                    share * 100)
    return share


def _refuse_scanned(share: float) -> None:
    """Raise the same refusal _check_text_layer uses (engine-present path)."""
    raise ScannedPdfError(
        f"{share:.0%} of pages are scans/OCR layers; OCR text poisons "
        "retrieval (KNOWN_ISSUES.md #4). Use a native-digital PDF, or "
        "pass allow_scanned=True (--allow-scanned) to ingest anyway.")


def _check_ocr_layer(kinds: list[str], allow_scanned: bool) -> float:
    """Refusal check when an OCR engine is injected. Pure.

    Hidden OCR-layer pages are never re-OCR'd, so a book that is mostly
    hidden OCR text gains nothing and still refuses. Image pages are OCR
    candidates, so they do not refuse here; a failed engine falls back to
    the old refusal after the page loop. Returns the scanned share.
    """
    share = scanned_share(kinds)
    real = sum(k != "empty" for k in kinds)
    hidden = sum(k == "ocr" for k in kinds)
    hidden_share = hidden / real if real else 0.0
    if hidden_share > SCANNED_MAX_SHARE and not allow_scanned:
        _refuse_scanned(hidden_share)
    if share:
        log.warning("%.0f%% of pages are scans/OCR layers (OCR applied "
                    "where possible)", share * 100)
    return share


def _ocr_limits(dpi: int | None, max_pixels: int | None,
                max_pages: int | None) -> tuple[int, int, int]:
    """Resolve the OCR render/page budgets once (explicit wins, None ->
    settings). Explicit values never read the global settings."""
    if dpi is not None and max_pixels is not None and max_pages is not None:
        return dpi, max_pixels, max_pages
    from .settings import get_settings

    settings = get_settings()
    return (settings.ocr_dpi if dpi is None else dpi,
            settings.ocr_max_pixels if max_pixels is None else max_pixels,
            settings.ocr_max_pages if max_pages is None else max_pages)


def _render_page(page, dpi: int, max_pixels: int) -> pymupdf.Pixmap:
    """Render the DISPLAYED page (rotation/crop applied) as an RGB raster,
    downscaling the zoom so width*height stays within max_pixels."""
    zoom = dpi / 72
    width = float(page.rect.width) * zoom
    height = float(page.rect.height) * zoom
    if width * height > max_pixels:
        zoom *= (max_pixels / (width * height)) ** 0.5
    return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom),
                           colorspace=pymupdf.csRGB, alpha=False)


def _ocr_page_blocks(page, engine: OcrEngine, *, dpi: int,
                     max_pixels: int) -> tuple[list[PageBlock], OcrQuality]:
    """OCR one image-only page into PageBlocks (engine errors propagate)."""
    pix = _render_page(page, dpi, max_pixels)
    lines = engine.recognize(pix.tobytes("png"))
    pairs = ocr_lines_to_blocks(
        lines, (pix.width, pix.height),
        (page.rect.width, page.rect.height))
    blocks = [PageBlock(text, bbox) for text, bbox in pairs]
    text = "\n\n".join(block.text for block in blocks)
    return blocks, ocr_quality(lines, text)


def parse_pdf(path: str | Path, system: str, sourcebook: str,
              chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP,
              allow_scanned: bool = False,
              jev_api_key: str | None = None,
              decision_sink=None,
              matter_judge: bool = False,
              parser: str = DEFAULT_PARSER,
              ruleset: RulesetRef | None = None, *,
               ocr_engine: OcrEngine | None = None,
              ocr_max_pages: int | None = None,
              ocr_dpi: int | None = None,
              ocr_max_pixels: int | None = None,
              strict_ocr_budget: bool = False) -> list[dict]:
    """Read a PDF and return a list of chunks with metadata.

    Args:
        path: path to a PDF in data/raw/
        system: system tag, e.g. "dnd-5e" (later "cyberpunk-red")
        sourcebook: short book name, e.g. "srd51"
        chunk_size: max chars per chunk (RecursiveCharacterTextSplitter)
        chunk_overlap: overlap chars between consecutive chunks
        allow_scanned: ingest even when most pages are scans/OCR layers
        jev_api_key: TypeSafe key for the Jev matter scan (matter_judge)
        decision_sink: where Jev matter decisions are recorded (decisions.py)
        matter_judge: judge boundary pages with Jev — sends their text to
            TypeSafe. Off by default: the local rule-based scan runs and no
            page text leaves the machine, key or not (TZ C4.4)
        parser: block parser, one of PARSERS; "docling" falls back to
            PyMuPDF (logged) when it is missing or fails
        ocr_engine: injected OCR engine; None keeps the old text-only path
        ocr_max_pages: per-document OCR page cap; None -> settings.ocr_max_pages
        ocr_dpi: OCR render resolution; None -> settings.ocr_dpi
        ocr_max_pixels: per-page render cap; None -> settings.ocr_max_pixels
        strict_ocr_budget: raise OcrBudgetExceeded when the OCR page budget
            is hit instead of warning and skipping the rest
    Raises:
        ScannedPdfError: mostly scanned PDF and allow_scanned is False
        OcrBudgetExceeded: strict_ocr_budget and the OCR page cap is hit
    Returns:
        List of chunk dicts, schema CHUNK_SCHEMA: "text", "system",
        "sourcebook", "page" (0-based index), "page_type" plus "schema",
        "chunk_id", "doc_id", "doc_sha256", "page_index", "page_label",
        "char_start", "char_end", "bbox", "section_path", "bbox_convention",
        "source_version", "parser_version", "chunker_version", "edition"
    """

    adapter = resolve_adapter(system)  # unknown domain fails before I/O
    _check_parser(parser)
    parser, chunk_size, chunk_overlap = _profiled(parser, chunk_size,
                                                  chunk_overlap)
    doc = pymupdf.open(path)
    try:
        try:
            doc_sha = file_sha256(path)
        except OSError as e:
            # The document opened (e.g. from a stream) but its file is not
            # readable: ids stay stable per path, not per content.
            log.warning("document bytes unreadable (%s); chunk ids keyed "
                        "on the path", type(e).__name__)
            doc_sha = hashlib.sha256(str(path).encode()).hexdigest()
        parsed = _parse_doc(
            doc, adapter, system=system, sourcebook=sourcebook,
            doc_sha=doc_sha,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            allow_scanned=allow_scanned, jev_api_key=jev_api_key,
            decision_sink=decision_sink, matter_judge=matter_judge,
            parser=parser, ruleset=ruleset,
            ocr_engine=ocr_engine, ocr_max_pages=ocr_max_pages,
            ocr_dpi=ocr_dpi, ocr_max_pixels=ocr_max_pixels,
            strict_ocr_budget=strict_ocr_budget)
        return parsed.chunks
    finally:
        doc.close()


def _check_parser(parser: str) -> None:
    if parser not in PARSERS:
        raise ValueError(f"unknown parser {parser!r}; known: {PARSERS}")


def _profiled(parser: str, chunk_size: int, chunk_overlap: int
              ) -> tuple[str, int, int]:
    """The options the ingest profile allows (P02.M01.S02.T03): under
    `baseline` (the default) an experimental parser or chunk size is
    ignored with a warning — one flag returns ingest to the proven
    PyMuPDF 800/120 until a structural profile passes its eval."""
    from .settings import get_settings

    proven = (DEFAULT_PARSER, CHUNK_SIZE, CHUNK_OVERLAP)
    asked = (parser, chunk_size, chunk_overlap)
    if asked == proven or get_settings().ingest_profile != "baseline":
        return asked
    log.warning("baseline ingest profile: parser=%s chunk=%d/%d ignored, "
                "using %s %d/%d (BASILISK_INGEST_PROFILE=experimental allows "
                "it)", *asked, *proven)
    return proven


@dataclass(frozen=True)
class _Parsed:
    chunks: list[dict]
    scanned_share: float
    parser_version: str
    # The asked-for parser failed and PyMuPDF parsed instead.
    fell_back: bool = False
    # OCR page-budget warning codes (P02.M02.S02.T01).
    warnings: frozenset[str] = frozenset()
    # OCR provenance (P02.M02.S02.T02): pages recognized, and how many of
    # them came back low quality.
    ocr_pages: int = 0
    ocr_low_quality_pages: int = 0


def _docling_blocks(doc, keep_hyphen, profile: TextProfile | None
                    ) -> tuple[dict[int, list[PageBlock]] | None, str]:
    """Docling's blocks per page and its version, or (None, PyMuPDF's
    version) when Docling is missing or fails — fail-safe: the document
    still ingests, with PyMuPDF."""
    try:
        from . import docling_parser
        converted = docling_parser.convert(doc.tobytes())
        return (docling_parser.pages_of(converted, keep_hyphen, profile),
                docling_parser.version())
    except Exception as e:
        log.warning("docling parser failed (%s); PyMuPDF parses instead",
                    type(e).__name__)
        return None, PARSER_VERSION


def _parse_doc(doc, adapter: DomainAdapter, *, system: str, sourcebook: str,
               doc_sha: str,
               chunk_size: int, chunk_overlap: int, allow_scanned: bool,
               jev_api_key: str | None, decision_sink,
               matter_judge: bool, parser: str = DEFAULT_PARSER,
               ruleset: RulesetRef | None = None,
               ocr_engine: OcrEngine | None = None,
               ocr_max_pages: int | None = None,
               ocr_dpi: int | None = None,
               ocr_max_pixels: int | None = None,
               strict_ocr_budget: bool = False) -> _Parsed:
    """Chunks of an open PDF; the caller owns `doc`. Shared by parse_pdf
    (a file) and ingest_document (bytes or a file).

    With an injected OCR engine, image-only pages are OCRed; text pages and
    hidden OCR layers keep the old extraction path (no duplicate text)."""
    if ruleset is not None and ruleset.system != system:
        raise ValueError("ruleset system must match the source domain")
    # An adapter's edition is a capability hint, not verified book metadata.
    ref = ruleset or RulesetRef(system=system)
    warnings: set[str] = set()
    if ocr_engine is None:
        kinds = None
        share = _check_text_layer(doc, allow_scanned)
        dpi = max_pixels = budget = 0
    else:
        dpi, max_pixels, budget = _ocr_limits(
            ocr_dpi, ocr_max_pixels, ocr_max_pages)
        try:
            kinds = [page_text_kind(doc.load_page(n))
                     for n in range(len(doc))]
        except Exception as e:
            log.warning("text-layer check skipped (%s)", type(e).__name__)
            kinds, share = None, 0.0
        else:
            share = _check_ocr_layer(kinds, allow_scanned)
    # Matter scan: boundary pages (while-scan both ends) get a page_type,
    # every chunk carries it as metadata. Nothing is deleted here —
    # filtering by page_type happens at query time. Default: local rules.
    matter = (_judge_matter(doc, sourcebook, adapter, jev_api_key,
                            decision_sink) if matter_judge else None)
    if matter is None:
        # Rules (default, or the judge failed); if even they fail, every
        # page defaults to Content (fail-safe: never eat content blindly).
        try:
            matter = heuristic_matter(
                lambda n: doc.load_page(n).get_text(), len(doc),
                adapter=adapter)
            tagged = {n: v["page_type"] for n, v in matter.items()
                      if v["page_type"] != "Content"}
            log.info("rule-based matter scan (%s) tagged %s",
                     sourcebook, tagged)
        except Exception as e:
            log.warning("matter scan skipped (%s); all pages default "
                        "Content", type(e).__name__)
            matter = {}

    drop_keys, keep_hyphen = _book_layout(doc)
    docling, version = (_docling_blocks(doc, keep_hyphen, adapter.text_profile)
                        if parser == "docling" else (None, PARSER_VERSION))

    # One engine identity per document; a fake or old engine without
    # engine_info still reports the package it stands in for.
    engine_info = (getattr(ocr_engine, "engine_info", None)
                   if ocr_engine is not None else None)
    if ocr_engine is not None and engine_info is None:
        engine_info = (OCR_ENGINE, ocr_engine_version())
    ocr_engine_name, ocr_version = engine_info or (None, None)

    chunks: list[dict] = []
    ocr_calls = 0
    ocr_done = 0
    ocr_pages = 0
    ocr_low_quality_pages = 0
    stop_ocr = False
    budget_warned = False
    units = UnitState()
    for n in range(len(doc)):
        cancel.check("ingest")
        page = doc.load_page(n)
        kind = kinds[n] if kinds is not None else None
        if kind == "empty":
            continue
        ocr_page = False
        quality: OcrQuality | None = None
        if kind == "image" and ocr_engine is not None:
            if stop_ocr:
                continue
            if ocr_calls >= budget:  # cap reached
                if strict_ocr_budget:
                    # Abort before any index build: the caller never sees
                    # a partial document.
                    raise OcrBudgetExceeded(
                        f"OCR page budget ({budget}) exceeded for "
                        f"{sourcebook}; ingest refused before indexing")
                warnings.add("OCR_PAGE_BUDGET")
                if not budget_warned:
                    budget_warned = True
                    log.warning(
                        "OCR page budget (%d) reached for %s; remaining "
                        "scan pages are skipped", budget, sourcebook)
                continue
            ocr_calls += 1
            try:
                blocks, quality = _ocr_page_blocks(
                    page, ocr_engine, dpi=dpi, max_pixels=max_pixels)
            except OcrUnavailable as e:
                log.warning("OCR unavailable (%s); scan pages are skipped",
                            type(e).__name__)
                stop_ocr = True
                continue
            except (OcrError, OSError) as e:
                log.warning("OCR failed on page %d (%s); page skipped",
                            n, type(e).__name__)
                continue
            except Exception as e:  # fail-safe: never kill the ingest job
                log.warning("OCR failed on page %d (%s); page skipped",
                            n, type(e).__name__)
                continue
            ocr_page = True
            ocr_pages += 1
            if quality.quality == "low":
                ocr_low_quality_pages += 1
                warnings.add("OCR_LOW_QUALITY")
            printed = None
        else:
            blocks, printed = page_blocks(page, drop_keys, keep_hyphen,
                                          adapter.text_profile)
            if docling is not None:  # the printed number still comes from PyMuPDF
                blocks = docling.get(n, [])
        labels, units = block_units([b.text for b in blocks],
                                    adapter.unit_patterns, adapter.unit_lines,
                                    adapter.text_profile, units)
        text = "\n\n".join(b.text for b in blocks)
        if len(text) < 100:
            continue
        if ocr_page:
            # The matter scan read the empty page; tag the text OCR found.
            page_type = heuristic_page_type(text, adapter)
            ocr_done += 1
            ocr_fields: dict = {
                "ocr": True, "ocr_engine": ocr_engine_name,
                "ocr_engine_version": ocr_version,
                "ocr_confidence": quality.confidence if quality else None,
                "ocr_quality": quality.quality if quality else None,
                "ocr_lines": quality.lines if quality else 0,
                "ocr_lang": OCR_LANG}
        else:
            page_type = matter.get(n, {}).get("page_type", "Content")
            ocr_fields = {"ocr": False}
        for fields in page_chunks(
                text, blocks, doc_id=sourcebook, doc_sha256=doc_sha,
                page_index=page.number, label=page_label(page, printed),
                chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                profile=adapter.text_profile, edition=ref.edition,
                parser_version=version, block_labels=labels):
            chunks.append({**fields, **ocr_fields, "system": system,
                           "sourcebook": sourcebook,
                           "page": page.number, "page_type": page_type,
                           "content_revision": ref.content_revision,
                           "rules_pack_version": ref.rules_pack_version})

    # Fail-safe: a dead engine on a mostly-scanned book is today's refusal;
    # a document where OCR did work keeps its text pages.
    if (ocr_done == 0 and not allow_scanned
            and share > SCANNED_MAX_SHARE):
        _refuse_scanned(share)
    return _Parsed(chunks, share, version,
                   fell_back=parser == "docling" and docling is None,
                   warnings=frozenset(warnings),
                   ocr_pages=ocr_pages,
                   ocr_low_quality_pages=ocr_low_quality_pages)


def _judge_matter(doc, sourcebook: str, adapter: DomainAdapter,
                  api_key: str | None, sink) -> dict[int, dict] | None:
    """Jev matter scan of the boundary pages; None when it fails.

    Page texts are read here, in the calling thread: the judge fans out to
    worker threads, and a PyMuPDF document must not be touched from them
    (TZ C4.3, CORE-60).
    """
    from .decide import MATTER_SCAN_CAP, boundary_ranges, scan_matter_boundaries

    try:
        front, back = boundary_ranges(len(doc), MATTER_SCAN_CAP)
        texts = {n: doc.load_page(n).get_text() for n in (*front, *back)}
        matter = scan_matter_boundaries(
            texts.__getitem__, len(doc), book=sourcebook, api_key=api_key,
            adapter=adapter, sink=sink)
    except Exception as e:
        log.warning("Jev matter scan failed (%s); rule-based scan instead",
                    type(e).__name__)
        return None
    counts: dict[str, int] = {}
    for v in matter.values():
        counts[v["page_type"]] = counts.get(v["page_type"], 0) + 1
    log.info("Jev matter scan (%s): %s", sourcebook, counts)
    return matter


def _book_layout(doc) -> tuple[frozenset[str], Callable[[str, str], bool] | None]:
    """Whole-book pass: running header keys + hyphen vocabulary.

    Fail-safe: any error -> strip nothing, glue hyphens as before (the
    book still ingests exactly like the old single-pass cleaning).
    """
    try:
        pages = []
        raw = []
        for n in range(len(doc)):
            page = doc.load_page(n)
            blocks = page.get_text("blocks")
            pages.append((float(page.cropbox.height), blocks))
            raw.extend(b[4] for b in blocks if b[4])
        keys = running_line_keys(pages)
        log.info("running headers/footers: %d pattern(s)", len(keys))
        return keys, hyphen_vocab(raw)
    except Exception as e:
        log.warning("layout pass skipped (%s); no header stripping",
                    type(e).__name__)
        return frozenset(), None


def heuristic_page_type(text: str,
                        adapter: DomainAdapter | None = None) -> str:
    """Rule-based page_type with the Jev taxonomy (Title/TOC/Index/Blank/
    Content). Blank/legal markers come from the domain adapter (None -> the
    only registered domain). Pure given the adapter.

    Measured on SRD 5.1: p.0 (legal) -> Title, p.1 ('intentionally left
    blank') -> Blank, p.2 (Races) -> Content.
    """
    flat = re.sub(r"[\t\r\xa0\u202f]", " ", text)
    body = flat.strip()
    low = body.lower()
    adapter = adapter or resolve_adapter(None)
    if len(body) < 100 or any(m in low for m in adapter.blank_markers):
        return "Blank"
    if len(body) < _LEGAL_MAX_CHARS and any(
            m in low for m in adapter.legal_markers):
        return "Title"
    lines = [ln.strip() for ln in flat.splitlines() if ln.strip()]
    if len(lines) >= 15 and \
            sum(bool(_INDEX_LINE.match(ln)) for ln in lines) >= 0.5 * len(lines):
        return "Index"
    if len(lines) >= 8 and \
            sum(bool(_PAGE_REF_LINE.search(ln)) for ln in lines) >= 0.5 * len(lines):
        return "TOC"
    return "Content"


def heuristic_matter(get_text, n_pages: int,
                     cap: int = MATTER_FALLBACK_CAP,
                     adapter: DomainAdapter | None = None) -> dict[int, dict]:
    """While-scan both ends until the first Content (inclusive), like the
    Jev scan, but with heuristic_page_type. Same {n: {page_type, confidence}}
    shape; confidence is None (rules, not a model)."""
    from .decide import boundary_ranges

    out: dict[int, dict] = {}
    for indices in boundary_ranges(n_pages, cap):
        for n in indices:
            kind = heuristic_page_type(get_text(n), adapter)
            out[n] = {"page_type": kind, "confidence": None}
            if kind == "Content":
                break
    return out


def _is_heading(text: str, profile: TextProfile) -> bool:
    """A short line that does not end like an entry and is no bullet: a
    heading, by the domain's profile. Pure."""
    # bool(text) first: text[-1] below must never see an empty string,
    # whatever upstream filtering does in the future.
    return (bool(text) and len(text) < profile.heading_max_chars
            and not text.startswith(tuple(profile.bullets))
            and text[-1] not in profile.entry_end)


# ---------------------------------------------------------- domain units
@dataclass(frozen=True)
class UnitState:
    """What a page's first block inherits (P02.M01.S02.T02): the last
    section heading, and a unit (kind, title) still open from the page
    before — a spell runs on across a page break."""

    section: str | None = None
    unit: tuple[str, str] | None = None


# A block's metadata: section_path (section, then the unit's title) and
# the unit's kind (None outside a unit).
BlockLabel = tuple[list[str], str | None]


def _label(section: str | None, unit: tuple[str, str] | None) -> BlockLabel:
    path = [section] if section else []
    return ([*path, unit[1]], unit[0]) if unit else (path, None)


def _unit_start(texts: list[str], i: int,
                compiled: list[tuple[UnitPattern, re.Pattern[str],
                                     re.Pattern[str] | None]]
                ) -> tuple[str, str, bool] | None:
    """(kind, title, title_before) of the unit block i starts, or None.
    Pure."""
    for pattern, head, then in compiled:
        m = head.fullmatch(texts[i])
        if not m:
            continue
        if then is not None and i + 1 < len(texts) and not then.match(texts[i + 1]):
            continue
        if pattern.title_before:
            if i == 0:  # the name is on the page before: not recognised
                continue
            return pattern.kind, texts[i - 1].strip(), True
        return pattern.kind, m.group("title").strip(), False
    return None


def block_units(texts: list[str], patterns: tuple[UnitPattern, ...],
                unit_lines: str | None, profile: TextProfile | None,
                state: UnitState) -> tuple[list[BlockLabel], UnitState]:
    """Label each block of a page with its section and unit (P02.M01.S02.
    T02), and the state the next page starts from. Pure.

    A block that starts a unit (an adapter pattern) opens it; a heading
    closes it and becomes the section — unless the heading is one of the
    unit's own short lines (`unit_lines`: a stat block's "Senses ...").
    Labels are metadata only: the chunk text is never changed (section
    breadcrumbs in the text were killed, ARCHITECTURE.md §4)."""
    prof = profile or _DEFAULT_PROFILE
    lines = re.compile(unit_lines) if unit_lines else None
    compiled = [(p, re.compile(p.head), re.compile(p.then) if p.then else None)
                for p in patterns]
    section, unit = state.section, state.unit
    before = section  # the section a heading replaced: a monster's name
    labels: list[BlockLabel] = []
    for i, text in enumerate(texts):
        started = _unit_start(texts, i, compiled)
        if started is not None:
            kind, title, title_before = started
            if title_before and labels and labels[-1] == _label(texts[i - 1], None):
                section = before  # the name looked like a heading: undo it
            unit = (kind, title)
            if title_before:
                labels[-1] = _label(section, unit)
        elif (_is_heading(text, prof) and text[0].isupper() and ". " not in text
              and not (unit and lines and lines.match(text))):
            # Lower-case start or ". " inside: a line the PDF cut out of a
            # paragraph ("sulfur) Duration: ..."), not a heading.
            before, section, unit = section, text, None
        labels.append(_label(section, unit))
    return labels, UnitState(section, unit)


def _glue_headings(page_text: str, profile: TextProfile | None = None) -> str:
    """Glue a heading to its whole entry (meta lines + body).

    A heading atom must never close a chunk: greedy merge would strand it
    at the tail of the previous chunk while its body opens the next one
    (observed: 'Fireball' glued to Finger of Death, '8d6' stranded alone).
    A spell/rule entry is heading + meta lines + body, so the heading
    absorbs forward through unterminated lines up to and including the
    first terminal-punctuated paragraph. Bullets stop absorption (lists
    already chunk well on their own). Oversized entries degrade gracefully:
    the splitter re-splits them by \\n as before.
    Entry paragraphs are joined with a SINGLE \\n (not \\n\\n): that is what
    makes the entry atomic — the splitter sees one block and keeps it whole
    while it fits chunk_size. Joining with \\n\\n would be a no-op.
    """
    prof = profile or _DEFAULT_PROFILE
    bullets = tuple(prof.bullets)
    paras = [p.strip() for p in page_text.split("\n\n") if p.strip()]

    def is_heading(p: str) -> bool:
        return _is_heading(p, prof)

    glued = []
    i = 0
    while i < len(paras):
        cur = paras[i]
        if not is_heading(cur):
            glued.append(cur)
            i += 1
            continue
        entry = [cur]
        i += 1
        while i < len(paras):
            nxt = paras[i]
            if nxt.startswith(bullets):
                break
            entry.append(nxt)
            i += 1
            if nxt[-1] in prof.entry_end:
                break
        glued.append("\n".join(entry))
    return "\n\n".join(glued)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               chunk_overlap: int = CHUNK_OVERLAP,
               profile: TextProfile | None = None) -> list[str]:
    """Split long page text into smaller pieces."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    # Headings first (see _glue_headings), then the standard split —
    # separators still mirror the cleaning output below.
    text = _glue_headings(text, profile)
    # Separators mirror the cleaning output: clean_page_blocks() emits
    # paragraphs joined by \n\n and bullet lines joined by \n, so the
    # splitter cuts on paragraph boundaries first.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


def piece_offsets(glued: str, pieces: list[str]) -> list[int]:
    """Start of each chunk_text piece in the heading-glued page text. Pure.

    Pieces come out in page order and may overlap, so each is searched from
    just after the previous start (as the splitter's own start_index does).
    """
    starts, cursor = [], 0
    for piece in pieces:
        at = glued.find(piece, cursor)
        if at < 0:  # not expected: pieces are substrings of the glued text
            at = cursor
        starts.append(at)
        cursor = at + 1
    return starts


def save_jsonl(chunks: list[dict], out_path: str | Path) -> None:
    """Save chunks to JSONL (one dict per line)."""
    import json

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    log.info("Saved %d chunks -> %s", len(chunks), out)


_SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


# ------------------------------------------- ingest as a library (TZ A2.1)
class UnsupportedFormatError(ValueError):
    """Not a document ingest can read (PDF only for now), or a damaged or
    password-protected one."""


class EmptyDocumentError(ValueError):
    """The document has no page with enough text to index."""


# The PDF header may sit after a few junk bytes (PDF 1.7, 7.5.2).
_PDF_MAGIC = b"%PDF-"
_PDF_MAGIC_WINDOW = 1024
# A text page share below this is reported: most pages had nothing to index.
_FEW_TEXT_SHARE = 0.5


@dataclass(frozen=True)
class IngestResult:
    """One parsed document, ready for index.add_document()."""

    doc_id: str
    sha256: str
    title: str
    pages: int | None
    chunks: list[dict]
    # Codes for the UI: PARTLY_SCANNED (some pages are scans/OCR layers),
    # FEW_TEXT_PAGES (most pages had too little text to index),
    # OCR_PAGE_BUDGET (the OCR page cap stopped scanning further pages).
    warnings: tuple[str, ...] = ()
    # Provenance kept in the manifest (P02.M01.S01.T01).
    source_version: str | None = None
    parser_version: str | None = None
    chunker_version: str | None = None
    edition: str | None = None
    content_revision: str | None = None
    rules_pack_version: str | None = None
    format: str = "pdf"
    # OCR provenance (P02.M02.S02.T02): 0 when no page was OCRed.
    ocr_pages: int = 0
    ocr_low_quality_pages: int = 0


def _ingest_pageless(data: bytes, *, format, domain: str, doc_id: str,
                      title: str | None, ruleset: RulesetRef | None) -> IngestResult:
    """Chunks of a normalized parsed document, with real line locators."""
    from array import array
    from bisect import bisect_right

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from .parsers import (
        TEXT_CHUNKER_VERSION,
        DocumentParseError,
        EmptyParseError,
        parse_document,
    )

    if ruleset is not None and ruleset.system != domain:
        raise ValueError("ruleset system must match the source domain")
    try:
        parsed = parse_document(data, format=format, domain=domain)
    except EmptyParseError as exc:
        raise EmptyDocumentError(str(exc)) from None
    except DocumentParseError as exc:
        raise UnsupportedFormatError(str(exc)) from None
    ref = ruleset or RulesetRef(system=domain)
    sha = hashlib.sha256(data).hexdigest()
    label = (title or "").strip() or doc_id
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP, add_start_index=True, strip_whitespace=False)
    chunks = []
    # One prefix scan: avoid counting all preceding lines again for every chunk.
    line_starts = array("Q")
    offset = 0
    for line in parsed.text.splitlines(keepends=True):
        line_starts.append(offset)
        offset += len(line)
    for block in parsed.blocks:
        cancel.check("ingest")
        block_signal = screen_text(block.text)
        for piece in splitter.create_documents([block.text]):
            start = block.char_start + int(piece.metadata["start_index"])
            end = start + len(piece.page_content)
            if start < block.char_start or parsed.text[start:end] != piece.page_content:
                raise UnsupportedFormatError("parser chunk offsets could not be preserved")
            digest = hashlib.sha256(
                f"{sha}\x1f{start}\x1f{piece.page_content}".encode()).hexdigest()[:12]
            chunks.append({"schema": CHUNK_SCHEMA, "text": piece.page_content,
                "system": domain, "sourcebook": doc_id, "doc_id": doc_id,
                "doc_sha256": sha, "source_version": sha, "title": label,
                "chunk_id": f"{doc_id}-l{start}-{digest}", "page": None,
                "page_index": None, "page_label": None, "bbox": [],
                "bbox_convention": None, "page_type": "Content",
                "char_start": start, "char_end": end,
                "section_path": list(block.section_path),
                "line_start": bisect_right(line_starts, start),
                "line_end": bisect_right(line_starts, max(start, end - 1)),
                "locator": block.locator, "format": format,
                "parser_version": parsed.parser_version,
                "chunker_version": TEXT_CHUNKER_VERSION, **ref.model_dump(),
                **screening_metadata(piece.page_content, inherited=block_signal)})
    warnings = parsed.warnings + (("SUSPICIOUS_CONTENT",) if any(
        c["screening_status"] == "suspicious" for c in chunks) else ())
    return IngestResult(doc_id=doc_id, sha256=sha, title=label, pages=None,
        chunks=chunks, warnings=warnings, source_version=sha,
        parser_version=parsed.parser_version, chunker_version=TEXT_CHUNKER_VERSION,
        edition=ref.edition, content_revision=ref.content_revision,
        rules_pack_version=ref.rules_pack_version, format=format)


def ingest_document(source: bytes | str | Path, *, domain: str | None,
                    doc_id: str, title: str | None = None,
                    allow_scanned: bool = False,
                    parser: str = DEFAULT_PARSER,
                    ruleset: RulesetRef | None = None,
                    format: str = "pdf",
                     ocr_engine: OcrEngine | None = None,
                    ocr_max_pages: int | None = None,
                    ocr_dpi: int | None = None,
                    ocr_max_pixels: int | None = None,
                    strict_ocr_budget: bool = False) -> IngestResult:
    """Parse one explicit-format upload into schema-3 chunks — no global paths,
    nothing written; the caller indexes the result (TZ A2.1).

    The format is judged by the bytes, never the file name. sha256 is of
    the bytes, so the same upload is recognised whatever it is called.
    The matter scan runs on local rules only: no page text leaves the
    machine during an upload. Cancellable between pages (cancel.check).
    `parser` is one of PARSERS; a Docling failure falls back to PyMuPDF
    and adds the PARSER_FALLBACK warning (parser_version says which ran).
    ocr_engine is injected by the caller (None -> text-only, as before);
    ocr_max_pages/ocr_dpi/ocr_max_pixels override the settings budgets.
    strict_ocr_budget refuses the document (OcrBudgetExceeded) when the OCR
    page cap is hit instead of keeping its text pages.
    Raises UnsupportedFormatError, ScannedPdfError, OcrBudgetExceeded,
    EmptyDocumentError
    (all ValueError) and ValueError for a bad doc_id, domain or parser.
    """
    adapter = resolve_adapter(domain)
    _check_parser(parser)
    if format != "pdf" and parser != DEFAULT_PARSER:
        raise ValueError("parser selection is supported only for PDF input")
    parser, _, _ = _profiled(parser, CHUNK_SIZE, CHUNK_OVERLAP)
    if not _SOURCE_ID_RE.match(doc_id):
        raise ValueError(f"doc_id must match {_SOURCE_ID_RE.pattern}, "
                         f"got {doc_id!r}")
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if format != "pdf":
        return _ingest_pageless(data, format=format, domain=adapter.id, doc_id=doc_id,
                                title=title, ruleset=ruleset)
    if _PDF_MAGIC not in data[:_PDF_MAGIC_WINDOW]:
        raise UnsupportedFormatError("not a PDF (only PDF is supported)")
    sha = hashlib.sha256(data).hexdigest()
    chunk_size, chunk_overlap = CHUNK_SIZE, CHUNK_OVERLAP
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise UnsupportedFormatError(
            f"unreadable PDF ({type(e).__name__})") from None
    try:
        if doc.needs_pass:
            raise UnsupportedFormatError("password-protected PDF")
        pages = len(doc)
        parsed = _parse_doc(
            doc, adapter, system=adapter.id, sourcebook=doc_id, doc_sha=sha,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            allow_scanned=allow_scanned, jev_api_key=None, decision_sink=None,
            matter_judge=False, parser=parser, ruleset=ruleset,
            ocr_engine=ocr_engine, ocr_max_pages=ocr_max_pages,
            ocr_dpi=ocr_dpi, ocr_max_pixels=ocr_max_pixels,
            strict_ocr_budget=strict_ocr_budget)
    finally:
        doc.close()
    chunks, share = parsed.chunks, parsed.scanned_share
    if not chunks:
        raise EmptyDocumentError(
            "no page has enough text to index (a scan without a text layer?)")
    label = (title or "").strip() or doc_id
    for c in chunks:
        c["title"] = label
    warnings = []
    if share > 0:
        warnings.append("PARTLY_SCANNED")
    if len({c["page"] for c in chunks}) < _FEW_TEXT_SHARE * pages:
        warnings.append("FEW_TEXT_PAGES")
    if parsed.fell_back:
        warnings.append("PARSER_FALLBACK")
    if any(c["screening_status"] == "suspicious" for c in chunks):
        warnings.append("SUSPICIOUS_CONTENT")
    warnings.extend(sorted(parsed.warnings))
    return IngestResult(doc_id=doc_id, sha256=sha, title=label, pages=pages,
                        chunks=chunks, warnings=tuple(warnings),
                        source_version=sha, parser_version=parsed.parser_version,
                        chunker_version=chunker_version(chunk_size, chunk_overlap),
                        edition=ruleset.edition if ruleset else None,
                        content_revision=ruleset.content_revision if ruleset else None,
                        rules_pack_version=ruleset.rules_pack_version if ruleset else None,
                        ocr_pages=parsed.ocr_pages,
                        ocr_low_quality_pages=parsed.ocr_low_quality_pages)


def main(argv: list[str] | None = None) -> None:
    """CLI: PDF -> <processed_dir>/<source-id>.jsonl for one domain.

    Example: python -m basilisk.ingest data/raw/Book.pdf --source-id book
    The source id lands in every chunk id, so it is explicit (no default):
    the old CLI wrote every book as "srd51" over the SRD file (CORE-56).
    """
    import argparse
    import logging as _logging

    # CLI only: .env -> process env (keys, BASILISK_*). The library itself
    # never loads .env, so an importing server never inherits these keys.
    from dotenv import load_dotenv

    from .credentials import Credentials
    from .decisions import cli_sink
    from .ocr import build_default_ocr_engine
    from .settings import get_settings

    load_dotenv()
    _logging.basicConfig(level=_logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="PDF -> JSONL chunks",
        epilog="OCR of pages without a text layer is configured with "
               "BASILISK_OCR_* settings (BASILISK_OCR_ENABLED, "
               "BASILISK_OCR_MODEL_DIR, BASILISK_OCR_DPI, "
               "BASILISK_OCR_MAX_PAGES, ...); no flag is needed.")
    parser.add_argument("pdf", help="path to the PDF")
    parser.add_argument("--source-id", required=True,
                        help="short book id, e.g. mybook (lowercase, -, _)")
    parser.add_argument("--domain", default=None,
                        help="domain id; default: BASILISK_DOMAIN, else the "
                             "only registered domain")
    parser.add_argument("--edition", help="verified rules edition (e.g. 2014 or 2024)")
    parser.add_argument("--content-revision", help="verified publication revision")
    parser.add_argument("--rules-pack-version", help="version of executable rules data")
    parser.add_argument("--out", default=None,
                        help="output JSONL (default: "
                             "<data_dir>/processed/<source-id>.jsonl)")
    parser.add_argument("--allow-scanned", action="store_true",
                        help="ingest even when most pages are scans")
    parser.add_argument("--parser", choices=PARSERS, default=DEFAULT_PARSER,
                        help="block parser; docling needs the `docling` "
                             "extra and falls back to pymupdf without it")
    parser.add_argument("--jev-matter", action="store_true",
                        help="judge front/back matter pages with Jev (sends "
                             "their text to TypeSafe; needs TYPESAFE_API_KEY). "
                             "Default: local rules, nothing leaves the machine")
    args = parser.parse_args(argv)
    if not _SOURCE_ID_RE.match(args.source_id):
        parser.error(f"--source-id must match {_SOURCE_ID_RE.pattern}, "
                     f"got {args.source_id!r}")
    try:
        domain = resolve_adapter(args.domain).id
        ruleset = RulesetRef(system=domain, edition=args.edition,
                             content_revision=args.content_revision,
                             rules_pack_version=args.rules_pack_version)
    except ValueError as e:
        parser.error(str(e))
    settings = get_settings()
    out = (Path(args.out) if args.out else
           settings.processed_dir / f"{args.source_id}.jsonl")
    ocr_engine = build_default_ocr_engine(settings)
    try:
        chunks = parse_pdf(args.pdf, system=domain, sourcebook=args.source_id,
                           allow_scanned=args.allow_scanned,
                           jev_api_key=(Credentials.from_env().typesafe
                                        if args.jev_matter else None),
                           decision_sink=cli_sink(),
                           matter_judge=args.jev_matter,
                           parser=args.parser, ruleset=ruleset,
                           ocr_engine=ocr_engine,
                           strict_ocr_budget=settings.ocr_strict_budget)
    except (ScannedPdfError, OcrBudgetExceeded) as e:
        raise SystemExit(f"ingest refused: {e}") from None
    finally:
        if ocr_engine is not None:
            ocr_engine.close()
    save_jsonl(chunks, out)


if __name__ == "__main__":
    main()
