# Parser port: Docling vs PyMuPDF (P02.M01.S02.T01)

Measured 2026-10-30 on SRD 5.1 (`data/raw/SRD_CC_v5.1.pdf`, 403 pages, a two-column book with ruleless tables and stat blocks), on a MacBook (CPU only).

- **Docling:** 2.145.0, layout and TableFormer models, OCR off.
- **PyMuPDF:** 1.28.2.
- **Same for both:** cleaning, chunking (800/120), encoder (multilingual-e5-small) and retrieval pipeline.
- **Isolation:** each arm was indexed in its own `BASILISK_DATA_DIR`; the working index was not touched.

**Decision:** PyMuPDF stays the default. Docling is an opt-in parser behind the port (`--parser docling`, the `docling` extra, `BASILISK_INGEST_PROFILE=experimental`), for books where PyMuPDF measurably fails. It is not used for SRD.

## Results

| | PyMuPDF | Docling |
|---|---|---|
| parse time (whole book) | 9.2 s | 236 s (×25) |
| peak memory (RSS) | 132 MB | 7.6 GB (×58) |
| errors | 0 | 0 |
| chunks / pages with chunks | 2643 / 400 | 2332 / 399 |
| mean chunk length | 540 chars | 600 chars |
| golden_qa scoped pipeline: PASS / FAIL / SKIP | 24 / 15 / 2 | 25 / 14 / 2 |
| vs `evals/baseline.json` | SAME 37, BETTER 2, **REGRESSION 0** | SAME 25, BETTER 10, **REGRESSION 4** |

### Reading order, tables, stat blocks

`scripts/parser_compare.py` checks text that must stay contiguous in one chunk. Every probe is found by both parsers:

| probe | kind | PyMuPDF | Docling |
|---|---|---|---|
| Armor: Plate row; Chain mail row | table | ✓ | ✓ |
| Weapons: Longsword, Dagger, Hand crossbow rows | table | ✓ | ✓ |
| Grappling heading + its first sentence (right column) | reading order | ✓ | ✓ |
| Opportunity attack sentence (right column) | reading order | ✓ | ✓ |
| Fireball name + school | reading order | ✓ | ✓ |
| Aboleth AC + HP; Adult Red Dragon HP | stat block | ✓ | ✓ |

- **Two-column pages.** Docling reads them left column first; PyMuPDF's text blocks already do the same on SRD.
- **Tables.** Docling recognises them as tables, but its grids are partial. The Armor table on page 63 comes out as a 3×6 grid that ends after "Padded", and the rest continues as separate items. The rows we flatten from its grids hold the same text as PyMuPDF's.
- **Running headers and footers.** Docling drops them by its own labels (furniture); PyMuPDF drops them by the repeat heuristic. Both give the same result.

### What changed retrieval

Docling's chunks are fewer and larger, because body items merge into longer blocks. That moves precise needles in both directions:

- **better:**
  - long rest (uk ×3);
  - full plate cost;
  - races and classes lists (uk, en);
  - spell save DC;
  - Fireball damage reasoning (uk ×2).
- **worse:**
  - grapple (uk and en): FAIL, the needle chunk drops out of the top 5;
  - Fireball damage (en): PASS with a worse rank;
  - opportunity attacks (en): PASS with a worse rank.

Net +1 PASS with 4 regressions does not pass the rule (zero REGRESSION vs baseline), and it costs 25× time and 58× memory per upload. That memory would not fit the server worker either.

## When to use Docling

Only per book, after a golden A/B on that book, where PyMuPDF loses structure. Candidates are scanned-layout or table-heavy books with ruled tables, or the RU PHB (not available locally, not measured here).

## The port

- **Docling** (`basilisk.docling_parser`) only replaces "page → text blocks". The PyMuPDF document still does:
  - the text-layer (scan) check;
  - the matter scan;
  - page labels.
  The blocks go through the same cleaning and chunking.
- **Version.** Each chunk's `parser_version` names the parser that actually ran.
- **Fallback.** If Docling is missing, or fails, PyMuPDF parses instead. The failure is logged by exception type, the result carries the `PARSER_FALLBACK` warning, and `parser_version` stays PyMuPDF's.
- **Dependency pin.** The extra resolves with the numpy<2 pin (ADR-0003) and moves no shared package (torch, transformers, numpy unchanged in `uv.lock`).

## Reproduce

```
uv sync --extra docling
BASILISK_DATA_DIR=/tmp/ab/pymupdf uv run basilisk ingest data/raw/SRD_CC_v5.1.pdf --source-id srd51 --parser pymupdf
BASILISK_INGEST_PROFILE=experimental BASILISK_DATA_DIR=/tmp/ab/docling uv run basilisk ingest data/raw/SRD_CC_v5.1.pdf --source-id srd51 --parser docling
BASILISK_DATA_DIR=/tmp/ab/<parser> uv run basilisk index /tmp/ab/<parser>/processed/srd51.jsonl
BASILISK_DATA_DIR=/tmp/ab/<parser> uv run python evals/run.py --compare-anyway
uv run python scripts/parser_compare.py /tmp/ab/pymupdf/processed/srd51.jsonl /tmp/ab/docling/processed/srd51.jsonl --names pymupdf docling
```

Time and memory come from `/usr/bin/time -l` around the ingest command.
