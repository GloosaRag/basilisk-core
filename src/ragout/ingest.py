"""Step 2 — Ingest: PDF -> clean chunks -> JSONL.

parse_pdf(): page loop (for page in doc) -> clean_page_blocks() ->
short-page filter (<100 chars) -> chunk_text() -> dicts with
{text, system, sourcebook, page (0-based PDF index)}.
Result: data/processed/<book>.jsonl, one dict per line.
chunk_text(): heading-gluing pre-pass (_glue_headings) +
RecursiveCharacterTextSplitter (800/120, separators
\\n\\n -> \\n -> space -> char).
Running headers are NOT stripped (see KNOWN_ISSUES.md #1).
"""

from __future__ import annotations

from pathlib import Path
import pymupdf
import re


def clean_block(raw_block: str) -> str:
    """Clean ONE block (a paragraph or a heading).

    FLOW: raw block -> clean paragraph.
    A lone \\n may remain ONLY between bullets of a list;
    paragraph boundaries are produced by clean_page_blocks via \\n\\n.
    - Important: normalize word separators (\\t, \\xa0) FIRST,
      and ONLY THEN join \\n — otherwise spaces between words are lost.
    """
    # 0. SRD розділяє КОЖНЕ слово через \t\r \xa0 — гасимо їх першими.
    text = raw_block.replace('\xa0', ' ').replace('\r', '\n').replace('\t', ' ')

    # 1. Дефіс переносу: "sneak-\nattack" -> "sneakattack".
    #    NOTE: справжній дефіс складних слів теж з'їдається (resourceconstrained).
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)

    # 2. Одиночний \n всередині блока -> пробіл (меж абзаців тут нема,
    #    блок і є один абзац, тому сміливо клеїмо все).
    text = re.sub(r'\n+', ' ', text)

    # 3. Схлопуємо подвійні пробіли.
    text = re.sub(r' +', ' ', text)

    # 4. Буллети — кожен з нового рядка: fitz кладе весь список
    #    одним блоком ("• a • b • c"), розрізаємо на окремі рядки.
    text = re.sub(r'\s*•\s*', '\n• ', text).strip()
    text = re.sub(r'^\n• ', '• ', text)
    return text.strip()

def clean_page_blocks(page) -> str:
    """Block-based page cleaning v2 (recommended for SRD).

    FLOW: page -> blocks (paragraph boundaries from fitz) -> clean each ->
    join with \\n\\n. Headings ('Divine Health') live in separate
    blocks, so they DON'T merge into body text.

    No header stripping — only digit-only page-number blocks are dropped
    (see KNOWN_ISSUES.md #1).

    Args:
        page: pymupdf Page.
    """
    parts: list[str] = []
    for b in page.get_text('blocks'):
        txt = b[4]
        if not txt or not txt.strip():
            continue
        # Окремий блок-номер сторінки ("32") — сміття без винятків:
        # число як чанк не несе смислу в жодному домені.
        if txt.strip().isdigit():
            continue
        c = clean_block(txt)
        if c:
            parts.append(c)
    return '\n\n'.join(parts)

def parse_pdf(path: str | Path, system: str, sourcebook: str) -> list[dict]:
    """Read a PDF and return a list of chunks with metadata.

    Args:
        path: path to a PDF in data/raw/
        system: system tag, e.g. "dnd-5e" (later "cyberpunk-red")
        sourcebook: short book name, e.g. "srd51"

    Returns:
        List of dicts: {"text", "system", "sourcebook", "page"}
    """

    doc = pymupdf.open(path)

    chunks: list[dict] = []
    for page in doc:
        text = clean_page_blocks(page)
        if len(text) < 100: continue
        for piece in chunk_text(text):
            chunk = {
                "text": piece,
                "system": system,
                "sourcebook": sourcebook,
                "page": page.number
            }
            chunks.append(chunk)

    return chunks


def _glue_headings(page_text: str) -> str:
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
    paras = [p.strip() for p in page_text.split("\n\n") if p.strip()]

    def is_heading(p: str) -> bool:
        return len(p) < 80 and not p.startswith("•") and p[-1] not in ".?!"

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
            if nxt.startswith("•"):
                break
            entry.append(nxt)
            i += 1
            if nxt[-1] in ".?!":
                break
        glued.append("\n".join(entry))
    return "\n\n".join(glued)


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    """Split long page text into smaller pieces."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    # Headings first (see _glue_headings), then the standard split —
    # separators still mirror the cleaning output below.
    text = _glue_headings(text)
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

    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/raw/SRD_CC_v5.1.pdf"
    chunks = parse_pdf(pdf, system="dnd-5e", sourcebook="srd51")
    save_jsonl(chunks, "data/processed/srd51.jsonl")
