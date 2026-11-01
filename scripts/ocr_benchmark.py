"""Benchmark the cost of ingesting allowed scans with OCR (P02.M02.S02.T03).

$0 and explicit: no network, no model download, and no writes except --out.
One engine is built once and reused for every PDF; the caller owns it.

Run: uv run python -m scripts.ocr_benchmark PDF [PDF ...] \\
       [--json] [--out PATH] [--allow-scanned]

Peak RSS is the process peak from getrusage (bytes on macOS, KiB on Linux),
so later rows can only stay equal or grow.
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import sys
import time
from pathlib import Path

from basilisk.ingest import ingest_document
from basilisk.ocr import OcrEngine, build_default_ocr_engine
from basilisk.settings import Settings, get_settings

_DOC_ID_JUNK = re.compile(r"[^a-z0-9_-]+")


def _doc_id(path: Path) -> str:
    """A valid --source-id from the file name (lowercase, -, _)."""
    stem = _DOC_ID_JUNK.sub("-", path.stem.lower()).strip("-_")
    return stem[:64] or "doc"


def _peak_rss_mb() -> float:
    """Peak resident memory of this process, in MB."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":  # Linux reports KiB
        raw *= 1024
    return raw / (1024 * 1024)


def _measure(path: Path, engine: OcrEngine, allow_scanned: bool,
             settings: Settings) -> dict[str, object]:
    doc_id = _doc_id(path)
    started = time.perf_counter()
    res = ingest_document(
        path, domain=settings.default_domain, doc_id=doc_id,
        allow_scanned=allow_scanned, ocr_engine=engine,
        ocr_dpi=settings.ocr_dpi, ocr_max_pixels=settings.ocr_max_pixels,
        ocr_max_pages=settings.ocr_max_pages)
    seconds = time.perf_counter() - started
    return {
        "pdf": str(path),
        "doc_id": doc_id,
        "seconds": round(seconds, 3),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "pages": res.pages,
        "chunks": len(res.chunks),
        "ocr_pages": res.ocr_pages,
        "ocr_low_quality_pages": res.ocr_low_quality_pages,
        "warnings": list(res.warnings),
    }


def _print_table(rows: list[dict[str, object]]) -> None:
    print(f"{'pdf':<40} {'sec':>8} {'rss MB':>8} {'pages':>6} "
          f"{'chunks':>7} {'ocr':>5} {'low':>5}  warnings")
    for row in rows:
        if "error" in row:
            print(f"{row['pdf']!s:<40} ERROR: {row['error']}")
            continue
        print(f"{row['pdf']!s:<40} {row['seconds']:>8} "
              f"{row['peak_rss_mb']:>8} {row['pages']:>6} "
              f"{row['chunks']:>7} {row['ocr_pages']:>5} "
              f"{row['ocr_low_quality_pages']:>5}  "
              f"{', '.join(row['warnings'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure OCR ingest cost on allowed scans ($0, no network)")
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDFs to ingest")
    parser.add_argument("--json", action="store_true",
                        help="print one JSON object per PDF instead of a table")
    parser.add_argument("--out", type=Path, default=None,
                        help="also write the JSON rows to this path")
    parser.add_argument("--allow-scanned", action="store_true",
                        help="ingest mostly-scanned PDFs as well")
    args = parser.parse_args(argv)

    settings = get_settings()
    engine = build_default_ocr_engine(settings)
    if engine is None:
        print('OCR is unavailable. Install the extra with '
              'pip install "basilisk[ocr]" and seed BASILISK_OCR_MODEL_DIR '
              '(or the Hugging Face cache).', file=sys.stderr)
        return 2

    rows: list[dict[str, object]] = []
    try:
        for path in args.pdfs:
            try:
                rows.append(_measure(path, engine, args.allow_scanned, settings))
            except Exception as e:  # report one bad PDF, keep the benchmark
                rows.append({"pdf": str(path),
                             "error": f"{type(e).__name__}: {e}"})
    finally:
        engine.close()

    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if args.json:
        sys.stdout.write(payload)
    else:
        _print_table(rows)
    if args.out is not None:
        args.out.write_text(payload, encoding="utf-8")
    return 0 if all("error" not in row for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
