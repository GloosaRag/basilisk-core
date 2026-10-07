"""Step 2 — Ingest: PDF -> clean chunks -> JSONL.

YOUR TASK: implement parse_pdf() and chunk_text().
Result: data/processed/<book>.jsonl, one dict per line:
  {"text": "...", "system": "dnd-5e", "sourcebook": "srd51", "page": 123}

Hints:
- Read page by page via fitz (PyMuPDF): doc.load_page(n).get_text()
- Strip running headers / page numbers (see TODO.md for the generic approach)
- For splitting use RecursiveCharacterTextSplitter
  (chunk_size=800, chunk_overlap=120) — you'll tune it later
"""

from __future__ import annotations

from pathlib import Path
import pymupdf


# -> list[dict]
def parse_pdf(path: str | Path, system: str, sourcebook: str) -> None:
    """Read a PDF and return a list of chunks with metadata.

    Args:
        path: path to a PDF in data/raw/
        system: system tag, e.g. "dnd-5e" (later "cyberpunk-red")
        sourcebook: short book name, e.g. "srd51"

    Returns:
        List of dicts: {"text", "system", "sourcebook", "page"}
    """

    doc = pymupdf.open(path)
    # TODO: 2) для кожної сторінки: get_text() + чистка
    
    # TODO: 3) поріж текст на чанки (див. chunk_text)
    # TODO: 4) додай system/sourcebook/page до кожного чанка
    return None
    raise NotImplementedError("Реалізуй мене на Кроці 2")


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    """Split long page text into smaller pieces."""
    # TODO: використай langchain_text_splitters або простий слайдинг-віндоу
    # pip-залежність: langchain-text-splitters (додамо якщо захочеш)
    # Поки можна написати вручну по символах/реченнях
    raise NotImplementedError("Реалізуй мене на Кроці 2")


def save_jsonl(chunks: list[dict], out_path: str | Path) -> None:
    """Save chunks to JSONL (one dict per line)."""
    import json

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    print(f"Saved {len(chunks)} chunks -> {out}")


if __name__ == "__main__":
    # Example: python -m ragout.ingest data/raw/srd51.pdf
    import sys

    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/raw/handbook2024_en.pdf"
    chunks = parse_pdf(pdf, system="dnd-5e", sourcebook="srd51")
    # save_jsonl(chunks, "data/processed/srd51.jsonl")
