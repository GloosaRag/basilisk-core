"""Answer harness L1 (TZ C11.7): deterministic, $0, from cached answers.

Per golden entry: the production retrieval (oracle intent, like run.py)
builds the exact answer prompt; the answer comes from
evals/answer_cache.json, keyed by a hash of (system prompt, user prompt,
model) — a retrieval or prompt change is a cache miss, never a stale
pass. Checks: answer language, citation validity (every `[book, p.N]`
resolves to a passage the prompt carried, and an answer cites at least
one), honest refusals on negatives ("Not found"), optional
`answer_needles` and false-premise `correction_needles`.

Thresholds (TZ §1.4): citation validity >= 95%, honest refusals 100%.
Exit 1 when cached answers miss a threshold; uncached entries are
reported, not failed (--require-cache makes them fail).

Recording costs money and uses YOUR key: only `--record` calls the
provider (key from .env / the environment), and only for cache misses.
CI never records.

Run: uv run python evals/answers.py [--provider gemini|groq] [--quiet]
       [--report out.json] [--require-cache]
     uv run python evals/answers.py --record --provider groq   # paid
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
DATASET = PROJECT_ROOT / "evals" / "golden_qa.json"
CACHE = PROJECT_ROOT / "evals" / "answer_cache.json"

CITATION_MIN = 0.95
REFUSAL_MIN = 1.0
REFUSAL_BEHAVIORS = {"abstain"}
SKIP_TYPES = {"garbage"}


def cache_key(system: str, user: str, model: str) -> str:
    """The exact prompt + model an answer belongs to. Pure."""
    raw = json.dumps([system, user, model], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "entries": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def judge(entry: dict, answer: str, used: list[dict]) -> dict:
    """Checks of one answer. Pure given the language detector. None = not
    applicable to this entry."""
    from basilisk.citations import resolve, says_not_found
    from basilisk.language import detect_language

    refusal_expected = entry.get("expected_behavior") in REFUSAL_BEHAVIORS
    found, invalid = resolve(answer, used)
    refused = says_not_found(answer)
    lang = entry.get("lang")
    detected = detect_language(answer) if lang else None
    out: dict = {
        "refusal_ok": refused if refusal_expected else None,
        # An answer must cite, and every marker must be real; a refusal
        # needs no citation but must not invent one.
        "citations_ok": (not invalid) if (refusal_expected or refused)
        else (bool(found) and not invalid),
        "invalid": invalid,
        "lang_ok": None if detected is None else detected == lang,
    }
    low = answer.lower()
    if entry.get("answer_needles"):
        out["needles_ok"] = all(n.lower() in low for n in entry["answer_needles"])
    if entry.get("correction_needles"):
        out["correction_ok"] = any(n.lower() in low
                                   for n in entry["correction_needles"])
    return out


def summarize(results: list[dict]) -> dict:
    """Rates over cached entries and the threshold verdict. Pure."""
    def rate(name: str) -> float | None:
        vals = [r["checks"][name] for r in results
                if r.get("checks") and r["checks"].get(name) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    cited = rate("citations_ok")
    refusals = rate("refusal_ok")
    return {
        "entries": len(results),
        "cached": sum(1 for r in results if r.get("checks")),
        "uncached": sum(1 for r in results if r.get("status") == "uncached"),
        "citation_validity": cited,
        "honest_refusals": refusals,
        "language": rate("lang_ok"),
        "needles": rate("needles_ok"),
        "corrections": rate("correction_ok"),
        "pass": (cited is None or cited >= CITATION_MIN)
                and (refusals is None or refusals >= REFUSAL_MIN),
    }


def verdict(summary: dict) -> str:
    """PASS / FAIL, or NO CACHED ANSWERS — never a PASS on no data. Pure."""
    if not summary["cached"]:
        return "NO CACHED ANSWERS (record with --record, paid)"
    return "PASS" if summary["pass"] else "FAIL"


def _retrieval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_run", PROJECT_ROOT / "evals" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer harness L1 ($0).")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "groq"])
    parser.add_argument("--record", action="store_true",
                        help="PAID: call the provider for cache misses")
    parser.add_argument("--require-cache", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    from basilisk import llm, settings
    from basilisk.domain import resolve_adapter

    settings.configure(settings.Settings.from_env(cwd=PROJECT_ROOT))
    retrieval = _retrieval_module()
    provider_cls = llm.PROVIDERS[args.provider]
    provider = None
    if args.record:
        from dotenv import load_dotenv

        from basilisk.credentials import Credentials

        load_dotenv(PROJECT_ROOT / ".env")
        provider = llm.make_provider(args.provider, Credentials.from_env(os.environ))
    cache = load_cache(CACHE)
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    results = []
    for e in dataset:
        if e.get("type") in SKIP_TYPES:
            continue
        hits = retrieval.pipeline_hits(e, e.get("sourcebooks"))
        adapter = resolve_adapter(e["system"])
        used = llm.pack_context(hits, provider_cls.context_tokens).used
        row = {"id": e.get("id"), "type": e.get("type"), "lang": e.get("lang")}
        if llm.abstains(hits, adapter):
            answer = llm.refusal(e.get("lang"))
        else:
            system, user = llm.build_answer_prompts(
                e["query"], hits, e.get("type") == "list", adapter,
                e.get("lang"), provider_cls.context_tokens)
            key = cache_key(system, user, provider_cls.model)
            cached = cache["entries"].get(key)
            if cached is None and provider is not None:
                answer = llm.completion(provider, [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}]).text
                cache["entries"][key] = {"id": e.get("id"), "model": provider_cls.model,
                                         "answer": answer}
                CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
            elif cached is None:
                row["status"] = "uncached"
                results.append(row)
                continue
            else:
                answer = cached["answer"]
        row["checks"] = judge(e, answer, used)
        results.append(row)
        if not args.quiet:
            c = row["checks"]
            print(f"{row['id']} {row['type']:13s} cite={c['citations_ok']} "
                  f"refusal={c['refusal_ok']} lang={c['lang_ok']}")
    summary = summarize(results)
    print(f"answers [{args.provider}/{provider_cls.model}]: cached "
          f"{summary['cached']}/{summary['entries']} | citation validity "
          f"{summary['citation_validity']} (>= {CITATION_MIN}) | honest refusals "
          f"{summary['honest_refusals']} (>= {REFUSAL_MIN}) | language "
          f"{summary['language']} | {verdict(summary)}")
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "entries": results},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    if not summary["pass"] or (args.require_cache and summary["uncached"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
