"""Крок 2 — Ingest: PDF -> чисті чанки -> JSONL.

ТВОЄ ЗАВДАННЯ: реалізувати parse_pdf() і chunk_text().
Результат: data/processed/<book>.jsonl, де кожен рядок:
  {"text": "...", "system": "dnd-5e", "sourcebook": "srd51", "page": 123}

Підказки:
- Читай посторінково через fitz (PyMuPDF): doc.load_page(n).get_text()
- Виріж повтори колонтитулів / номери сторінок руками після огляду PDF
- Для нарізки використай RecursiveCharacterTextSplitter
  (chunk_size=800, chunk_overlap=120) — крутитимеш пізніше
"""

from __future__ import annotations

from pathlib import Path


def parse_pdf(path: str | Path, system: str, sourcebook: str) -> list[dict]:
    """Прочитати PDF і повернути список чанків з метаданими.

    Args:
        path: шлях до PDF в data/raw/
        system: тег системи, напр. "dnd-5e" (потім "cyberpunk-red")
        sourcebook: коротка назва книги, напр. "srd51"

    Returns:
        Список dict: {"text", "system", "sourcebook", "page"}
    """
    # TODO: 1) відкрий fitz.open(path)
    # TODO: 2) для кожної сторінки: get_text() + чистка
    # TODO: 3) поріж текст на чанки (див. chunk_text)
    # TODO: 4) додай system/sourcebook/page до кожного чанка
    raise NotImplementedError("Реалізуй мене на Кроці 2")


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    """Порізати довгий текст сторінки на менші шматки."""
    # TODO: використай langchain_text_splitters або простий слайдинг-віндоу
    # pip-залежність: langchain-text-splitters (додамо якщо захочеш)
    # Поки можна написати вручну по символах/реченнях
    raise NotImplementedError("Реалізуй мене на Кроці 2")


def save_jsonl(chunks: list[dict], out_path: str | Path) -> None:
    """Зберегти чанки в JSONL (один dict на рядок)."""
    import json

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    print(f"Saved {len(chunks)} chunks -> {out}")


if __name__ == "__main__":
    # Приклад запуску: python -m tomeshard.ingest data/raw/srd51.pdf
    import sys

    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/raw/srd51.pdf"
    chunks = parse_pdf(pdf, system="dnd-5e", sourcebook="srd51")
    save_jsonl(chunks, "data/processed/srd51.jsonl")
