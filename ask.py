"""Ask the ragout RAG from the terminal (retrieve + generate).

Run: uv run python ask.py "Що вміє чаклун дикої магії?"
Options: --provider {gemini,groq} --k 5 --system dnd-5e --books all --vec --per-book --jev --no-intent --content-only
Intent routing (Jev) is ON unless --no-intent: list_all queries get
k=15 vec-only + list-ALL prompt; anything else follows the flags below.
out_of_scope/chitchat labels are detected but do NOT change behavior yet
(measured false positives would refuse valid questions — see probe).
"""

import argparse
import logging
import sys

from ragout.llm import GeminiProvider, GroqProvider, answer
from ragout.retrieve import fanout_search, hybrid_search, per_book_search, search

PROVIDERS = {"gemini": GeminiProvider, "groq": GroqProvider}
log = logging.getLogger("ragout.ask")


def parse_books_arg(value: str) -> list[str] | None:
    """'all' -> None (no filter); otherwise stripped non-empty book names."""
    if value.strip().lower() == "all":
        return None
    return [b.strip() for b in value.split(",") if b.strip()]


def _positive_int(value: str) -> int:
    iv = int(value)
    if iv < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {iv}")
    return iv


def _emit_answer(query: str, hits: list[dict], provider, list_all: bool) -> int:
    """Print the final answer to stdout; on LLM error report to stderr.

    Returns a process exit code (0 ok, 1 error) — never leaks tracebacks.
    """
    try:
        print(answer(query, hits, provider, list_all=list_all))
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: answer generation failed ({type(e).__name__})",
              file=sys.stderr)
        return 1
    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(message)s")
    parser = argparse.ArgumentParser(description="Ask the ragout RAG.")
    parser.add_argument("query", help="Question (any language)")
    parser.add_argument("--k", type=_positive_int, default=None,
                        help="top-k chunks (default: 15 for list queries, 5 otherwise)")
    parser.add_argument("--system", default="dnd-5e",
                        help='"dnd-5e" or "all" to search everywhere')
    parser.add_argument("--books", default="all",
                        help='comma-separated sourcebooks or "all" '
                             '(e.g. --books srd51,handbook2024ru)')
    parser.add_argument("--provider", default="gemini", choices=sorted(PROVIDERS))
    parser.add_argument("--vec", action="store_true",
                        help="plain vector search instead of hybrid")
    parser.add_argument("--per-book", action="store_true",
                        help="top-k from EACH book, round-robin (cross-book coverage)")
    parser.add_argument("--jev", action="store_true",
                        help="Jev passage gate before generation (needs TYPESAFE_API_KEY)")
    parser.add_argument("--gate-k", type=_positive_int, default=None,
                        help="chunks retrieved for the Jev gate to judge "
                             "(default: 20 for list queries, 10 otherwise; "
                             "kept few go to the answer)")
    parser.add_argument("--no-intent", action="store_true",
                        help="skip Jev intent routing (today's fixed path)")
    parser.add_argument("--content-only", action="store_true",
                        help="filter non-Content page types (opt-in: kills junk, "
                             "may cost list recall — measured mixed)")
    args = parser.parse_args()

    # Intent routing: list_all -> wide vec-only + list-ALL prompt.
    # Anything else (incl. low-confidence and out_of_scope/chitchat labels)
    # follows the flags below unchanged — abstain behavior stays OFF until
    # the labels earn it (probe: valid questions misrouted at 0.68-0.70).
    intent, list_all = "default", False
    if not args.no_intent:
        try:
            from ragout.decide import INTENT_CONFIDENCE_MIN, detect_intent

            det = detect_intent(args.query)
            log.info("[intent: %s %.2f]", det['intent'], det['confidence'])
            if (det["intent"] == "list_all"
                    and det["confidence"] >= INTENT_CONFIDENCE_MIN):
                intent, list_all = "list_all", True
        except Exception as e:
            log.warning("[intent routing skipped (%s)]", type(e).__name__)

    system = None if args.system == "all" else args.system
    books = parse_books_arg(args.books)
    co = args.content_only
    # Explicit --k always wins; otherwise intent decides the width.
    k = args.k if args.k is not None else (15 if intent == "list_all" else 5)
    # Gate judges breadth; the answer gets only kept.
    # Gate width follows intent (lists need recall breadth, others need a
    # safety margin over k=5 — fireball sat at rank ~6-10): 20 for lists,
    # 10 otherwise. Explicit --gate-k always wins. Without --jev the gate
    # width is irrelevant — retrieve exactly k.
    if args.jev:
        width = (args.gate_k if args.gate_k is not None
                 else (20 if intent == "list_all" else 10))
    else:
        width = k
    # Translation fan-out (RETRIEVAL only): selected books resolve to
    # distinct langs via LangMap; each lang group is searched with its
    # translated query on an equal share of width (width-invariant: the Jev
    # gate below never sees more than width candidates). Fail-safe collapses
    # to today's single-search path when translation adds nothing.
    # The Jev gate and the answer prompt keep the RAW query — judges and
    # generators must see what the user actually asked.
    if args.per_book:
        mode_fn = per_book_search
    elif args.vec or intent == "list_all":
        # list_all goes vec-only: measured hybrid HURTS lists (vec 6-7/9
        # vs hyb 3/9 — BM25 rewards the rare category word in monster lore).
        mode_fn = search
    else:
        mode_fn = hybrid_search
    hits = fanout_search(args.query, k=width, system=system,
                         sourcebooks=books, content_only=co,
                         search_fn=mode_fn)
    if args.jev:
        from ragout.decide import gate, kept

        try:
            gated = gate(args.query, hits)
            kept_n = len([r for r in gated if r["route"] == "include"])
            log.info("[jev gate: %d/%d kept]", kept_n, len(gated))
            hits = kept(gated)
        except Exception as e:
            # Fail-safe: transient Jev errors must not kill the answer —
            # ungated hits are today's default path.
            log.warning("[jev gate failed (%s); using ungated hits]",
                        type(e).__name__)
    if _emit_answer(args.query, hits, PROVIDERS[args.provider](),
                     list_all=list_all):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
