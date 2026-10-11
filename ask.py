"""Ask the ragout RAG from the terminal (retrieve + generate).

Run: uv run python ask.py "Що вміє чаклун дикої магії?"
Options: --provider {gemini,groq} --k 5 --system dnd-5e --books all --vec --per-book --jev
"""

import argparse

from ragout.llm import GeminiProvider, GroqProvider, answer
from ragout.retrieve import hybrid_search, per_book_search, search

PROVIDERS = {"gemini": GeminiProvider, "groq": GroqProvider}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the ragout RAG.")
    parser.add_argument("query", help="Question (any language)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--system", default="dnd-5e",
                        help='"dnd-5e" or "all" to search everywhere')
    parser.add_argument("--books", default="all",
                        help='comma-separated sourcebooks or "all" '
                             '(e.g. --books srd51,handbook2024ru)')
    parser.add_argument("--provider", default="gemini", choices=sorted(PROVIDERS))
    parser.add_argument("--vec", action="store_true",
                        help="plain vector search instead of hybrid")
    parser.add_argument("--per-book", action="store_true",
                        help="top-k from EACH book, RRF-merged (cross-book coverage)")
    parser.add_argument("--jev", action="store_true",
                        help="Jev passage gate before generation (needs TYPESAFE_API_KEY)")
    args = parser.parse_args()

    import sys

    system = None if args.system == "all" else args.system
    books = None if args.books == "all" else args.books.split(",")
    if args.per_book:
        hits = per_book_search(args.query, k=args.k, system=system,
                               sourcebooks=books)
    else:
        search_fn = search if args.vec else hybrid_search
        hits = search_fn(args.query, k=args.k, system=system,
                         sourcebooks=books)
    if args.jev:
        from ragout.decide import gate, kept

        gated = gate(args.query, hits)
        kept_n = len([r for r in gated if r["route"] == "include"])
        print(f"[jev gate: {kept_n}/{len(gated)} kept]", file=sys.stderr)
        hits = kept(gated)
    print(answer(args.query, hits, PROVIDERS[args.provider]()))


if __name__ == "__main__":
    main()
