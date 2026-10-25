"""Ask the ragout RAG from the terminal (retrieve + generate).

Run: uv run python ask.py "Що вміє чаклун дикої магії?"
Options: --provider {gemini,groq} --k 5 --domain dnd-5e --books all --vec --per-book --jev --no-intent --content-only
Intent routing (Jev) is ON unless --no-intent: list_all queries get
k=15 vec-only + list-ALL prompt; anything else follows the flags below.
out_of_scope/chitchat labels are detected but do NOT change behavior yet
(measured false positives would refuse valid questions — see probe).
"""

import argparse
import logging
import sys

from pydantic import ValidationError

from ragout.api import (AskRequest, Credentials, Ports, RagEngine,
                        RagoutError)
from ragout.decisions import cli_sink
from ragout.llm import PROVIDERS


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


def main() -> None:
    # CLI only: .env -> process env (keys, RAGOUT_*). The library itself
    # never loads .env, so an importing server never inherits these keys.
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(message)s")
    parser = argparse.ArgumentParser(description="Ask the ragout RAG.")
    parser.add_argument("query", help="Question (any language)")
    parser.add_argument("--k", type=_positive_int, default=None,
                        help="top-k chunks (default: 15 for list queries, 5 otherwise)")
    parser.add_argument(
        "--domain", default=None,
        help='domain id (see ragout.adapters) or "all"; default: '
             'RAGOUT_DOMAIN, else the only registered domain')
    # Pre-ADR-0002 spelling, kept so old commands keep working.
    parser.add_argument("--system", dest="domain", help=argparse.SUPPRESS)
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
    parser.add_argument("--log-queries", action="store_true",
                        help="keep raw query text in decisions.jsonl "
                             "(default: a hash and the length only)")
    args = parser.parse_args()

    # Thin wrapper over the public facade (ragout.api) — the same entry
    # point ragout-server uses, so CLI and server cannot drift apart.
    try:
        req = AskRequest(
            query=args.query, domain=args.domain,
            sources=parse_books_arg(args.books), k=args.k,
            gate_k=args.gate_k, provider=args.provider,
            vector_only=args.vec, per_source=args.per_book,
            use_gate=args.jev, use_intent=not args.no_intent,
            content_only=args.content_only)
    except ValidationError as e:
        parser.error(str(e))
    try:
        sink = cli_sink(include_query=args.log_queries)
        result = RagEngine(ports=Ports(decision_sink=sink)).ask(
            req, Credentials.from_env())
    except RagoutError as e:
        # Code + message, never a traceback (exit 1).
        print(f"Error [{e.code}]: {e}", file=sys.stderr)
        raise SystemExit(1) from None
    print(result.answer)


if __name__ == "__main__":
    main()
