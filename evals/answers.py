"""Answer harness L1 (TZ C11.7): deterministic, $0, from recorded answers.

Per golden entry: the production retrieval (oracle intent, like run.py)
builds the exact answer prompt; the answer comes from a versioned
baseline, keyed by a hash of (system prompt, user prompt, model) — a
retrieval or prompt change is a MISS, never a stale pass. Checks: answer
language, citation validity (every `[book, p.N]` resolves to a passage
the prompt carried, and an answer cites at least one), honest refusals
on negatives ("Not found"), optional `answer_needles` and false-premise
`correction_needles`.

Thresholds (TZ §1.4): citation validity >= 95%, honest refusals 100%.
A missing or stale answer is INCOMPLETE, not PASS. Exit 1 when the
baseline is incomplete or misses a threshold.

Recording costs money and uses YOUR key: only `--record` calls the
provider (key from .env / the environment), and only for misses. CI
never records. The committed baseline stores answers and prompt keys,
never retrieved passages.

Run: uv run python evals/answers.py [--baseline path] [--quiet]
       [--report out.json]
     uv run python evals/answers.py --record --provider gemini  # paid
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
DATASET = PROJECT_ROOT / "evals" / "golden_qa.json"
BASELINE = PROJECT_ROOT / "evals" / "answer_baseline.json"

CITATION_MIN = 0.95
REFUSAL_MIN = 1.0
REFUSAL_BEHAVIORS = {"abstain"}
SKIP_TYPES = {"garbage"}
BASELINE_VERSION = 1


def cache_key(system: str, user: str, model: str) -> str:
    """The exact prompt + model an answer belongs to. Pure."""
    raw = json.dumps([system, user, model], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def refusal_key(entry: dict, used: list[dict], answer: str) -> str:
    """A local refusal depends on its wording, language and context, not
    on a provider. Pure."""
    context = [(str(hit.get("id")), hit.get("text")) for hit in used]
    raw = json.dumps(["refusal", entry.get("lang"), context, answer],
                     ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_baseline(path: Path) -> dict:
    """Read a recorded baseline; a missing file is empty, never a pass."""
    if not path.exists():
        return {"version": BASELINE_VERSION, "run": {}, "entries": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != BASELINE_VERSION or not isinstance(
            data.get("entries"), dict):
        raise ValueError(f"unsupported answer baseline {path} (version "
                         f"{data.get('version')!r})")
    return data


def save_baseline(path: Path, baseline: dict) -> None:
    """Write atomically: a crash never leaves a half-recorded fixture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(baseline, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def prompt_set_hash(entries: dict) -> str:
    """Identity of the whole prompt set; any prompt change moves it. Pure."""
    keys = {eid: item.get("prompt_sha256") for eid, item in sorted(entries.items())}
    raw = json.dumps(keys, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def corpus_metadata() -> dict:
    """Index identity a recorded answer belongs to (no passages)."""
    from basilisk.settings import get_settings

    meta_path = get_settings().meta_path
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status": "missing"}
    return {
        "build": meta.get("build"),
        "corpus_revision": meta.get("corpus_revision"),
        "content_hash": meta.get("content_hash"),
        "model": meta.get("model"),
        "count": meta.get("count"),
        "books": sorted(Path(b).name for b in meta.get("books", [])),
    }


def corpus_matches(recorded: dict, current: dict) -> bool:
    """Same books, encoder and chunk count. Pure.

    The build id and corpus revision are informational: a rebuild by the
    CI pipeline may legitimately produce a different build id. Paths are
    already reduced to file names.
    """
    if not recorded or recorded.get("status") == "missing":
        return False
    same = all(recorded.get(key) == current.get(key)
               for key in ("books", "model", "count"))
    if not same:
        return False
    if not recorded.get("content_hash") or not current.get("content_hash"):
        return False
    return recorded["content_hash"] == current["content_hash"]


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
        # Reported, not gated here: an answer entry that refuses is a
        # quality gap, not a silently valid answer.
        "unexpected_refusal": None if refusal_expected else refused,
        # A refusal is not an answer: it is not a citation pass. It still
        # must not invent a marker, which is checked separately.
        "citations_ok": None if refused else (bool(found) and not invalid),
        "refusal_no_invented_citation": ((not invalid)
                                         if refusal_expected else None),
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
    """Rates over recorded entries and the threshold verdict. Pure.

    Needles and corrections are reported, not gated here: their phrasing
    depends on the answer language. #31 adds per-class thresholds.
    """
    def rate(name: str) -> float | None:
        vals = [r["checks"][name] for r in results
                if r.get("checks") and r["checks"].get(name) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    cited = rate("citations_ok")
    refusals = rate("refusal_ok")
    refusal_citations = rate("refusal_no_invented_citation")
    unexpected = rate("unexpected_refusal")
    unexpected_count = sum(1 for r in results if r.get("checks")
                           and r["checks"].get("unexpected_refusal") is True)
    refusal_citation_failures = sum(
        1 for r in results if r.get("checks")
        and r["checks"].get("refusal_no_invented_citation") is False)
    refusal_failures = sum(
        1 for r in results if r.get("checks")
        and r["checks"].get("refusal_ok") is False)
    checked = sum(1 for r in results if r.get("checks"))
    stale = sum(1 for r in results if r.get("status") == "stale")
    uncached = sum(1 for r in results if r.get("status") == "uncached")
    complete = bool(results) and checked == len(results) and not stale and not uncached
    return {
        "entries": len(results),
        "cached": checked,
        "stale": stale,
        "uncached": uncached,
        "complete": complete,
        "citation_validity": cited,
        "honest_refusals": refusals,
        "refusal_failures": refusal_failures,
        "refusal_citations": refusal_citations,
        "unexpected_refusals": unexpected,
        "unexpected_refusal_count": unexpected_count,
        "refusal_citation_failures": refusal_citation_failures,
        "language": rate("lang_ok"),
        "needles": rate("needles_ok"),
        "corrections": rate("correction_ok"),
        "pass": complete
                and (cited is None or cited >= CITATION_MIN)
                and refusal_failures == 0
                and refusal_citation_failures == 0
                and unexpected_count == 0,
    }


def verdict(summary: dict) -> str:
    """PASS / FAIL / INCOMPLETE — never a PASS on missing data. Pure."""
    if not summary["cached"] and not summary["stale"]:
        return "NO CACHED ANSWERS (record with --record, paid)"
    if not summary["complete"]:
        return (f"INCOMPLETE BASELINE ({summary['stale']} stale, "
                f"{summary['uncached']} missing)")
    return "PASS" if summary["pass"] else "FAIL"


def _retrieval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_run", PROJECT_ROOT / "evals" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def index_rows() -> dict[str, dict]:
    """Index rows by id, for replay without retrieval (no MT at replay)."""
    from basilisk.retrieve import open_index

    return {row.id: {"id": row.id, "text": row.text,
                     "metadata": row.metadata}
            for row in open_index().rows}


def replay_entry(entry: dict, item: dict | None, rows: dict[str, dict],
                 adapter: object, provider_cls: object
                 ) -> tuple[str, str | None, list[dict]]:
    """Replay one recorded answer without retrieval. Pure given llm helpers.

    Returns (status, answer, used); status is recorded / stale / uncached.
    """
    from basilisk import llm

    if item is None:
        return "uncached", None, []
    if item.get("source") == "local-refusal":
        answer = llm.refusal(entry.get("lang"))
        key = refusal_key(entry, [], answer)
        used: list[dict] = []
    else:
        used_ids = item.get("used_ids")
        if used_ids is None:
            return "stale", None, []
        try:
            used = [rows[chunk_id] for chunk_id in used_ids]
        except KeyError:
            return "stale", None, []
        system, user = llm.build_answer_prompts(
            entry["query"], used, entry.get("type") == "list", adapter,
            entry.get("lang"), provider_cls.context_tokens)
        key = cache_key(system, user, provider_cls.model)
    if item.get("prompt_sha256") != key:
        return "stale", None, used
    return "recorded", item["answer"], used


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer harness L1 ($0).")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "groq"])
    parser.add_argument("--record", action="store_true",
                        help="PAID: call the provider for baseline misses")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="seconds between provider calls (free-tier TPM)")
    parser.add_argument("--baseline", default=str(BASELINE),
                        help="versioned answer fixture (default: %(default)s)")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    if args.delay < 0 or not math.isfinite(args.delay):
        parser.error("--delay must be a finite non-negative number")

    from basilisk import llm, settings
    from basilisk.domain import GroundingPolicy, resolve_adapter

    settings.configure(settings.Settings.from_env(cwd=PROJECT_ROOT))
    retrieval = _retrieval_module()
    provider_cls = llm.PROVIDERS[args.provider]
    provider = None
    if args.record:
        from dotenv import load_dotenv

        from basilisk.credentials import Credentials

        load_dotenv(PROJECT_ROOT / ".env")
        provider = llm.make_provider(args.provider, Credentials.from_env(os.environ))
    baseline_path = Path(args.baseline)
    baseline = load_baseline(baseline_path)
    recorded = baseline["entries"]
    expected_hash = baseline.get("run", {}).get("prompt_set_sha256")
    if not args.record and recorded:
        if not expected_hash:
            print("answer baseline has no prompt-set provenance; record a "
                  "new fixture", file=sys.stderr)
            sys.exit(2)
        if expected_hash != prompt_set_hash(recorded):
            print("answer baseline provenance mismatch; record a new fixture",
                  file=sys.stderr)
            sys.exit(2)
    corpus = corpus_metadata()
    if not args.record and recorded and not corpus_matches(
            baseline.get("run", {}).get("corpus", {}), corpus):
        print("answer baseline was recorded on a different corpus; "
              "record a new one with --record", file=sys.stderr)
        sys.exit(2)
    record_run = ({
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": args.provider, "model": provider_cls.model,
        "temperature": 0.0, "seed": None, "corpus": corpus,
    } if args.record else None)

    def persist() -> None:
        """Run metadata and the prompt-set identity land with every answer,
        so an interrupted paid run is never ambiguous."""
        if record_run is not None:
            baseline["run"] = {**record_run,
                               "prompt_set_sha256": prompt_set_hash(recorded)}
            save_baseline(baseline_path, baseline)

    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    results = []
    rows = None if args.record else index_rows()
    for e in dataset:
        if e.get("type") in SKIP_TYPES:
            continue
        adapter = resolve_adapter(e["system"])
        entry_id = e.get("id") or cache_key(e.get("query", ""), "", "")
        row = {"id": entry_id, "type": e.get("type"), "lang": e.get("lang"),
               "class": e.get("class"), "edition": e.get("edition"),
               "acceptance": bool(e.get("acceptance"))}
        item = recorded.get(entry_id)
        if args.record:
            hits = retrieval.pipeline_hits(e, e.get("sourcebooks"))
            screened = llm.screen_hits(
                hits, strict=adapter.grounding is GroundingPolicy.STRICT)
            used = llm.pack_context(
                screened, provider_cls.context_tokens).used
            if llm.abstains(hits, adapter):
                answer = llm.refusal(e.get("lang"))
                key = refusal_key(e, [], answer)
                used_ids = []
                source, model, prov = "local-refusal", None, None
            else:
                system, user = llm.build_answer_prompts(
                    e["query"], screened, e.get("type") == "list", adapter,
                    e.get("lang"), provider_cls.context_tokens)
                key = cache_key(system, user, provider_cls.model)
                used_ids = [h["id"] for h in used]
                source, model, prov = "provider", provider_cls.model, args.provider
                if (item is not None and item.get("prompt_sha256") == key
                        and item.get("used_ids") == used_ids):
                    answer = item["answer"]
                else:
                    if args.delay:
                        time.sleep(args.delay)
                    answer = llm.completion(provider, [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user}]).text
                    if not answer:
                        raise RuntimeError(f"{entry_id}: provider returned no text")
            fresh = {"prompt_sha256": key, "answer": answer, "used_ids": used_ids,
                     "source": source, "model": model, "provider": prov}
            if item != fresh:
                recorded[entry_id] = fresh
                persist()
        else:
            status, answer, used = replay_entry(e, item, rows, adapter,
                                               provider_cls)
            if status != "recorded":
                row["status"] = status
                results.append(row)
                continue
        row["status"] = "recorded"
        row["checks"] = judge(e, answer, used)
        results.append(row)
        if not args.quiet:
            c = row["checks"]
            print(f"{row['id']} {row['type']:13s} cite={c['citations_ok']} "
                  f"refusal={c['refusal_ok']} lang={c['lang_ok']}")
    if args.record:
        persist()
    summary = summarize(results)
    print(f"answers [{args.provider}/{provider_cls.model}]: recorded "
          f"{summary['cached']}/{summary['entries']} | citation validity "
          f"{summary['citation_validity']} (>= {CITATION_MIN}) | honest refusals "
          f"{summary['honest_refusals']} (>= {REFUSAL_MIN}) | refusal citations "
          f"{summary['refusal_citations']} | unexpected refusals "
          f"{summary['unexpected_refusals']} | language "
          f"{summary['language']} | needles {summary['needles']} | corrections "
          f"{summary['corrections']} | {verdict(summary)}")
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"run": baseline.get("run", {}),
                                   "summary": summary, "entries": results},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    if not summary["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
