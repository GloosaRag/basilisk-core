"""Translation eval: every golden_qa query + its translations + recall.

For each eval entry: translate the query into every other index language
(via basilisk.translate, live MarianMT), run hybrid_search (baseline) and
fanout_search, and report needle recall side by side. Read-only: no code
or index mutation.

Run: uv run python scripts/eval_translation.py [--out .tmp/eval/translation-eval.md]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Anchored at the repo, not the cwd (C11.6: it only worked from the root
# and read data/index/meta.json past BASILISK_DATA_DIR).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

EVALS = PROJECT_ROOT / "evals" / "golden_qa.json"
DEFAULT_OUT = str(PROJECT_ROOT / ".tmp" / "eval" / "translation-eval.md")


def needle_recall(hits: list[dict], needles: list[str]) -> tuple[int, int]:
    """(found, total) via case-insensitive substring, same as eval_lang_gap."""
    texts = [(h.get("text") or "").lower() for h in hits]
    found = sum(1 for n in needles
                if any(n.lower() in t for t in texts))
    return found, len(needles)


def run_entry(entry: dict, index_langs: list[str]) -> dict:
    """One eval entry: translations + baseline/fanout recall. Never raises."""
    from basilisk.retrieve import fanout_search, hybrid_search
    from basilisk.translate import translate

    q = entry.get("query", "")
    qlang = (entry.get("lang") or "uk").lower()
    k = int(entry.get("k", 10))
    system = entry["system"]
    books = entry.get("sourcebooks")
    needles = entry.get("needles", [])

    translations = {}
    for lang in index_langs:
        if lang != qlang:
            try:
                translations[lang] = translate(q, qlang, lang)
            except Exception as e:
                translations[lang] = f"<error {type(e).__name__}>"

    result: dict = {"query": q, "lang": qlang, "type": entry.get("type"),
                    "translations": translations, "k": k}
    if not needles or entry.get("expected_behavior") in ("abstain", "no-crash"):
        result["skipped_recall"] = entry.get("expected_behavior")
        return result
    try:
        base = hybrid_search(q, k=k, system=system, sourcebooks=books)
        result["base_recall"] = needle_recall(base, needles)
    except Exception as e:
        result["base_error"] = f"{type(e).__name__}: {e}"
    try:
        fan = fanout_search(q, k=k, system=system, sourcebooks=books)
        result["fanout_recall"] = needle_recall(fan, needles)
    except Exception as e:
        result["fanout_error"] = f"{type(e).__name__}: {e}"
    return result


def format_entry(r: dict) -> str:
    lines = [f"### [{r['lang']}/{r['type']}] {r['query']}"]
    for lang, text in r["translations"].items():
        lines.append(f"- -> {lang}: {text}")
    if "skipped_recall" in r:
        lines.append(f"- recall: skipped ({r['skipped_recall']})")
    else:
        if "base_error" in r:
            lines.append(f"- baseline: ERROR {r['base_error']}")
        else:
            f, t = r["base_recall"]
            lines.append(f"- baseline hybrid: **{f}/{t}**")
        if "fanout_error" in r:
            lines.append(f"- fanout: ERROR {r['fanout_error']}")
        else:
            f, t = r["fanout_recall"]
            lines.append(f"- fanout: **{f}/{t}**")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Translation quality eval.")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    import json as _json

    from basilisk import settings

    settings.configure(settings.Settings.from_env(cwd=PROJECT_ROOT))
    entries = _json.loads(EVALS.read_text(encoding="utf-8"))
    try:
        meta = _json.loads(settings.get_settings().meta_path.read_text(
            encoding="utf-8"))
        index_langs = sorted(set(meta.get("languages", {}).values())
                             - {"unknown"})
    except (OSError, ValueError) as e:
        sys.exit(f"no index manifest ({type(e).__name__}): build the index first")
    print(f"index langs: {index_langs}, entries: {len(entries)}")

    results = [run_entry(e, index_langs) for e in entries]
    scored = [r for r in results if "base_recall" in r and "fanout_recall" in r]
    base_hit = sum(1 for r in scored if r["base_recall"][0] == r["base_recall"][1])
    fan_hit = sum(1 for r in scored if r["fanout_recall"][0] == r["fanout_recall"][1])
    improved = sum(1 for r in scored
                   if r["fanout_recall"][0] > r["base_recall"][0])
    regressed = sum(1 for r in scored
                    if r["fanout_recall"][0] < r["base_recall"][0])

    lines = ["# Translation eval: queries + translations + recall",
             f"- index langs: {index_langs}",
             f"- scored entries: {len(scored)}/{len(entries)}",
             f"- full-recall entries: baseline {base_hit} vs fanout {fan_hit}",
             f"- improved: {improved}, regressed: {regressed}", ""]
    lines += [format_entry(r) + "" for r in results]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"written: {out}")
    print(f"full-recall: baseline {base_hit} vs fanout {fan_hit} "
          f"(improved {improved}, regressed {regressed})")


if __name__ == "__main__":
    main()
