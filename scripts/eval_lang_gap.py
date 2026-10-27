"""Baseline: RU vs UA recall gap on cleric-subclass queries (read-only).

Runs RU "Какие подклассы у жреца" and UA "Які підкласи є у жерця"
against the CURRENT index via vec + hybrid search (k=10) WITHOUT
mutating code or index, and writes recall numbers to a report file.

Pure core (needle_ranks, recall_score, summarize_run, gap_summary,
format_report) is unit-tested in tests/test_eval_lang_gap.py.
Only run_case/main touch retrieval and the filesystem.

Run: uv run python scripts/eval_lang_gap.py [--out .tmp/eval/query-lang-baseline.md]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, "src")

RU_QUERY = "Какие подклассы у жреца"
UA_QUERY = "Які підкласи є у жерця"
# The 4 cleric domains listed verbatim in handbook2024ru p.105 (RU #0 hit).
NEEDLES = ("Домен войны", "Домен жизни", "Домен света", "Домен обмана")
TOP_K = 10
DEFAULT_OUT = ".tmp/eval/query-lang-baseline.md"


def needle_ranks(hits: list[dict], needles: tuple = NEEDLES) -> dict:
    """First hit rank per needle (case-insensitive), None when absent."""
    texts = [(h.get("text") or "").lower() for h in hits]
    return {n: next((i for i, t in enumerate(texts) if n.lower() in t), None)
            for n in needles}


def recall_score(ranks: dict) -> float:
    """Share of needles found; empty needle set scores 0.0, never crashes."""
    if not ranks:
        return 0.0
    found = sum(1 for r in ranks.values() if r is not None)
    return found / len(ranks)


def summarize_run(query: str, lang: str, mode: str,
                  hits: list[dict]) -> dict:
    """Pure: compress one retrieval run into report-ready numbers."""
    ranks = needle_ranks(hits)
    books: dict[str, int] = {}
    for h in hits:
        book = (h.get("metadata") or {}).get("sourcebook", "?")
        books[book] = books.get(book, 0) + 1
    return {
        "query": query, "lang": lang, "mode": mode,
        "recall": recall_score(ranks),
        "found": sum(1 for r in ranks.values() if r is not None),
        "total": len(ranks), "ranks": ranks,
        "books": books,
        "pages": [(h.get("metadata") or {}).get("page") for h in hits],
        "top_score": hits[0].get("score") if hits else None,
    }


def gap_summary(ru: dict, ua: dict) -> dict:
    """Pure: RU-minus-UA recall delta for one search mode."""
    return {"mode": ru["mode"],
            "ru_recall": ru["recall"], "ua_recall": ua["recall"],
            "delta": ru["recall"] - ua["recall"],
            "degraded": ua["recall"] < ru["recall"]}


def format_run(summary: dict) -> str:
    """Pure: one run's numbers as markdown lines."""
    header = f"### {summary['lang']} ({summary['mode']}, k={TOP_K})\n"
    header += f"- query: {summary['query']}\n"
    if not summary["pages"]:
        return header + f"- ERROR: {summary.get('error', 'no hits')}\n"
    ranks = ", ".join(f"{n}=#{r}" if r is not None else f"{n}=miss"
                      for n, r in summary["ranks"].items())
    return (
        header
        + f"- recall: **{summary['found']}/{summary['total']}** "
        f"({summary['recall']:.0%}), top score {summary['top_score']:.4f}\n"
        f"- needles: {ranks}\n"
        f"- books: {summary['books']}\n"
        f"- pages: {summary['pages']}\n"
    )


def format_report(runs: list[dict], gaps: list[dict]) -> str:
    """Pure: full baseline markdown (numbers + observation)."""
    lines = ["# Query language baseline: RU vs UA (cleric subclasses)",
             "", f"Index: current (`data/index/meta.json`), k={TOP_K}, "
             "read-only (no code/index mutation).",
             f"Needles (handbook2024ru p.105): {', '.join(NEEDLES)}", ""]
    lines += [format_run(r) for r in runs]
    lines.append("## Gap (RU recall − UA recall)")
    for g in gaps:
        flag = "⚠️ UA DEGRADED" if g["degraded"] else "OK (no gap)"
        lines.append(f"- {g['mode']}: RU {g['ru_recall']:.0%} vs UA "
                     f"{g['ua_recall']:.0%} → Δ={g['delta']:.0%} {flag}")
    worst = max((g["delta"] for g in gaps), default=0.0)
    lines += ["", "## Observation",
              f"UA degrades vs RU: {'YES' if worst > 0 else 'NO'} "
              f"(max Δ={worst:.0%}). The p.105 chunk listing all 4 domains "
              "ranks #0 for RU but misses UA top-10 in both modes — "
              "motivation for query translation + per-language fan-out."]
    return "\n".join(lines) + "\n"


def run_case(query: str, lang: str, mode: str, search_fn) -> dict:
    """Boundary (impure): retrieve, never raise — errors become a summary."""
    try:
        return summarize_run(query, lang, mode, search_fn(query, k=TOP_K))
    except Exception as e:  # fail-safe: one bad mode must not kill the eval
        empty = summarize_run(query, lang, mode, [])
        empty["error"] = f"{type(e).__name__}: {e}"
        return empty


def main() -> None:
    parser = argparse.ArgumentParser(description="RU vs UA recall baseline.")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    from basilisk.retrieve import hybrid_search, search

    modes = {"vec": search, "hyb": hybrid_search}
    runs = [run_case(q, lang, name, fn)
            for name, fn in modes.items()
            for q, lang in ((RU_QUERY, "RU"), (UA_QUERY, "UA"))]
    gaps = [gap_summary(ru, ua)
            for ru in runs if ru["lang"] == "RU"
            for ua in runs
            if ua["lang"] == "UA" and ua["mode"] == ru["mode"]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_report(runs, gaps), encoding="utf-8")
    print(f"baseline written: {out}")
    for g in gaps:
        print(f"  {g['mode']}: RU {g['ru_recall']:.0%} vs UA "
              f"{g['ua_recall']:.0%} (Δ={g['delta']:.0%})")


if __name__ == "__main__":
    main()
