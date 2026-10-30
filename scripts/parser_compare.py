"""Compare two parses of one book (P02.M01.S02.T01): PyMuPDF vs Docling.

Reads two chunk JSONL files (`basilisk ingest --parser ...`) and prints a
Markdown report: chunk and page counts, and probes — text that must stay
contiguous inside ONE chunk for retrieval to find it whole:
  - table rows (SRD tables have no ruling lines; ARCHITECTURE.md §4),
  - sentences that cross a line or a column on two-column pages,
  - stat-block lines.
A probe is a regex over one chunk's text (newlines count as spaces).
Retrieval quality itself is measured by evals/run.py on an index of each
parse; this report explains its differences. $0, no model calls.

Run: uv run python scripts/parser_compare.py A.jsonl B.jsonl \\
       [--names pymupdf docling]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PROBES: list[tuple[str, str, str]] = [
    # (kind, what, regex)
    ("table", "Armor: Plate row", r"Plate.{0,30}1,500 gp.{0,10}18"),
    ("table", "Armor: Chain mail row", r"Chain mail.{0,20}75 gp.{0,10}16"),
    ("table", "Weapons: Longsword row", r"Longsword.{0,20}15 gp.{0,10}1d8 slashing"),
    ("table", "Weapons: Dagger row", r"Dagger.{0,20}2 gp.{0,10}1d4 piercing"),
    ("table", "Weapons: Hand crossbow row",
     r"[Cc]rossbow, hand.{0,20}75 gp.{0,10}1d6 piercing"),
    ("order", "Grappling: heading + sentence",
     r"Grappling When you want to grab a creature or wrestle with it, you can "
     r"use the Attack action to make a special melee attack, a grapple"),
    ("order", "Opportunity attack sentence",
     r"You can make an opportunity attack when a hostile creature that you "
     r"can see moves out of your reach"),
    ("order", "Fireball: name + school",
     r"Fireball.{0,80}3rd-level evocation"),
    ("stat", "Aboleth: AC and HP",
     r"Armor Class 17 \(natural armor\).{0,10}Hit Points 135"),
    ("stat", "Adult Red Dragon: HP", r"Hit Points 256"),
]


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def probe_hits(chunks: list[dict], pattern: str) -> int:
    """Chunks whose text (newlines as spaces) matches `pattern`. Pure."""
    rx = re.compile(pattern, re.S)
    return sum(bool(rx.search(re.sub(r"\s+", " ", c["text"]))) for c in chunks)


def summary(chunks: list[dict]) -> dict[str, object]:
    sizes = [len(c["text"]) for c in chunks]
    return {
        "chunks": len(chunks),
        "pages with chunks": len({c["page_index"] for c in chunks}),
        "mean chunk chars": round(sum(sizes) / len(sizes)) if sizes else 0,
        "parser_version": sorted({c.get("parser_version") for c in chunks}),
    }


def report(a: list[dict], b: list[dict], names: tuple[str, str]) -> str:
    lines = [f"| | {names[0]} | {names[1]} |", "|---|---|---|"]
    sa, sb = summary(a), summary(b)
    lines += [f"| {k} | {sa[k]} | {sb[k]} |" for k in sa]
    lines += ["", f"| probe | kind | {names[0]} | {names[1]} |",
              "|---|---|---|---|"]
    for kind, what, rx in PROBES:
        ha, hb = probe_hits(a, rx), probe_hits(b, rx)
        lines.append(f"| {what} | {kind} | {'✓' if ha else '✗'} ({ha}) "
                     f"| {'✓' if hb else '✗'} ({hb}) |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--names", nargs=2, default=("A", "B"))
    args = parser.parse_args(argv)
    print(report(load(args.a), load(args.b), tuple(args.names)))


if __name__ == "__main__":
    main()
