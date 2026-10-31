"""`basilisk` — one command line for the core (TZ C1.7, C7.1).

  basilisk ask QUERY [flags]        retrieve + answer (needs a provider key)
  basilisk search QUERY [flags]     retrieval only, no LLM ($0)
  basilisk ingest PDF --source-id   PDF -> JSONL chunks
  basilisk index CHUNKS.jsonl...    JSONL -> index (+ LangMap)
  basilisk status | warmup          index/models state as JSON
  basilisk models pull | status     fetch / check the models queries need

ask and search go through basilisk.api — the same facade the server uses.
Exit codes by error class: 0 ok, 1 runtime/provider failure, 2 usage or
invalid input (incl. unknown domain), 3 index not ready, 4 missing key.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from typing import Any, TypeVar

from pydantic import ValidationError

from .api import (
    AskRequest,
    BasiliskError,
    ExecutionContext,
    IndexNotReadyError,
    MissingCredentialsError,
    Ports,
    RagEngine,
    RulesetRef,
    SearchRequest,
    UnknownDomainError,
)
from .credentials import Credentials
from .decisions import cli_sink

R = TypeVar("R", bound=SearchRequest)

EXIT_OK, EXIT_FAILURE, EXIT_USAGE, EXIT_NO_INDEX, EXIT_NO_KEY = 0, 1, 2, 3, 4


def exit_code(error: BaseException) -> int:
    """Exit status for an error, by class. Pure."""
    if isinstance(error, MissingCredentialsError):
        return EXIT_NO_KEY
    if isinstance(error, IndexNotReadyError):
        return EXIT_NO_INDEX
    if isinstance(error, (UnknownDomainError, ValidationError)):
        return EXIT_USAGE
    return EXIT_FAILURE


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


def _retrieval_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("query", help="question (any language)")
    p.add_argument("--k", type=_positive_int, default=None,
                   help="top-k chunks (default: 15 for list queries, 5 otherwise)")
    p.add_argument("--domain", default=None,
                   help='domain id (see basilisk.adapters) or "all"; default: '
                        "BASILISK_DOMAIN, else the only registered domain")
    # Pre-ADR-0002 spelling, kept so old commands keep working.
    p.add_argument("--system", dest="domain", help=argparse.SUPPRESS)
    p.add_argument("--books", default="all",
                   help='comma-separated source ids or "all" '
                        "(e.g. --books book_a,book_b)")
    p.add_argument("--vec", action="store_true",
                   help="plain vector search instead of hybrid")
    p.add_argument("--per-book", action="store_true",
                   help="top-k from EACH book, round-robin (cross-book coverage)")
    p.add_argument("--jev", action="store_true",
                   help="Jev passage gate (needs TYPESAFE_API_KEY)")
    p.add_argument("--gate-k", type=_positive_int, default=None,
                   help="chunks the Jev gate judges (default: 20 for list "
                        "queries, 10 otherwise)")
    p.add_argument("--no-intent", action="store_true",
                   help="skip Jev intent routing")
    p.add_argument("--content-only", action="store_true",
                   help="filter non-Content page types (opt-in: kills junk, "
                        "may cost list recall — measured mixed)")
    p.add_argument("--log-queries", action="store_true",
                   help="keep raw query text in decisions.jsonl "
                        "(default: a hash and the length only)")
    p.add_argument("--edition", help="explicit rules edition (e.g. 2014 or 2024)")
    p.add_argument("--content-revision", help="restrict to a publication revision")
    p.add_argument("--rules-pack-version", help="restrict to an executable rules version")
    p.add_argument("--compare-editions", action="store_true",
                   help="explicitly allow other known editions of this system")


def build_parser() -> argparse.ArgumentParser:
    from .llm import PROVIDERS

    parser = argparse.ArgumentParser(prog="basilisk", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="retrieve + answer")
    _retrieval_flags(ask)
    ask.add_argument("--provider", default="gemini", choices=sorted(PROVIDERS))

    search = sub.add_parser("search", help="retrieval only, no LLM")
    _retrieval_flags(search)

    ingest = sub.add_parser("ingest", help="PDF -> JSONL chunks",
                            add_help=False)
    ingest.add_argument("args", nargs=argparse.REMAINDER)
    index = sub.add_parser("index", help="JSONL chunks -> index")
    index.add_argument("jsonl", nargs="*", help="chunk files (one per book)")
    index.add_argument("--migrate", action="store_true",
                       help="convert a pre-0.4 (Chroma) index to the current "
                            "format, reusing its vectors (needs the "
                            "`migrate` extra)")

    index.add_argument("--checkpoint", action="store_true",
                       help="seal current build for local recovery")
    index.add_argument("--replay-build", metavar="BUILD",
                       help="stage replay from sealed versioned chunks; no switch")
    index.add_argument("--activate-build", metavar="BUILD",
                       help="switch to verified same-corpus build (also rollback)")
    index.add_argument("--expect-build", metavar="BUILD",
                       help="required active identity for snapshot maintenance")

    sub.add_parser("status", help="index and core state (JSON)")
    sub.add_parser("warmup", help="load the per-process models (JSON report)")

    models = sub.add_parser("models", help="fetch or check required models")
    models.add_argument("action", choices=["pull", "status"])
    return parser


def _request(cls: type[R], args: argparse.Namespace, **extra: Any) -> R:
    from .domain import resolve_adapter

    ruleset = None
    if any((args.edition, args.content_revision, args.rules_pack_version)):
        try:
            system = resolve_adapter(args.domain).id
        except ValueError as exc:
            raise UnknownDomainError(str(exc)) from None
        ruleset = RulesetRef(system=system,
                             edition=args.edition, content_revision=args.content_revision,
                             rules_pack_version=args.rules_pack_version)
    return cls(query=args.query, domain=args.domain,
               sources=parse_books_arg(args.books), k=args.k,
               gate_k=args.gate_k, vector_only=args.vec,
               per_source=args.per_book, use_gate=args.jev,
               use_intent=not args.no_intent, content_only=args.content_only,
               ruleset=ruleset, compare_editions=args.compare_editions,
               **extra)


def _engine(args: argparse.Namespace) -> RagEngine:
    return RagEngine(ports=Ports(
        decision_sink=cli_sink(include_query=args.log_queries)))


def _print_json(model: Any) -> None:
    print(json.dumps(model.model_dump(), ensure_ascii=False, indent=2))


def _cmd_ask(args: argparse.Namespace) -> int:
    result = _engine(args).ask(_request(AskRequest, args, provider=args.provider),
                               Credentials.from_env(),
                               context=ExecutionContext.local())
    print(result.answer)
    return EXIT_OK


def _cmd_search(args: argparse.Namespace) -> int:
    result = _engine(args).search(_request(SearchRequest, args),
                                  Credentials.from_env(),
                                  context=ExecutionContext.local())
    print(f"intent={result.intent} k={result.k} width={result.width} "
          f"query_lang={result.query_lang}")
    for i, hit in enumerate(result.hits, 1):
        print(f"\n=== #{i} {hit.source} p.{hit.page} score={hit.score:.3f} ===")
        print(hit.text[:800])
    return EXIT_OK


def _cmd_models(args: argparse.Namespace) -> int:
    from .models import model_status, pull_models, required_models
    from .retrieve import load_lang_map

    try:
        lang_map = load_lang_map()
    except Exception:
        lang_map = None
    specs = required_models(lang_map or None)
    states = (pull_models(specs) if args.action == "pull"
              else model_status(specs))
    for s in states:
        mark = "ok  " if s.ok else "MISS"
        print(f"{mark} {s.spec.label:<8} {s.spec.model_id}"
              + (f"  ({s.detail})" if s.detail else ""))
    return EXIT_OK if all(s.ok for s in states) else EXIT_FAILURE


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; returns the exit status (see module docstring)."""
    # CLI only: .env -> process env (keys, BASILISK_*). The library itself
    # never loads .env, so an importing server never inherits these keys.
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(message)s")
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:  # argparse: --help -> 0, bad usage -> 2
        return int(e.code or 0)

    try:
        if args.command == "ask":
            return _cmd_ask(args)
        if args.command == "search":
            return _cmd_search(args)
        if args.command == "ingest":
            from .ingest import main as ingest_main

            ingest_main(args.args)
            return EXIT_OK
        if args.command == "index":
            from .index import build_index, migrate_from_chroma

            maintenance = args.checkpoint or args.replay_build or args.activate_build
            modes = sum(bool(value) for value in (args.migrate, args.jsonl,
                args.checkpoint, args.replay_build, args.activate_build))
            if modes != 1 or bool(maintenance) != bool(args.expect_build):
                parser.error("index: choose one operation; maintenance requires --expect-build")
            if maintenance:
                from .snapshots import activate_checkpoint, checkpoint, stage_replay
                from .store import IndexFormatError

                try:
                    if args.checkpoint:
                        result = checkpoint(expected_build=args.expect_build)
                    elif args.replay_build:
                        result = stage_replay(args.replay_build, expected_build=args.expect_build)
                    else:
                        result = activate_checkpoint(args.activate_build,
                                                     expected_build=args.expect_build)
                except IndexFormatError as exc:
                    raise IndexNotReadyError(str(exc)) from None
                except (OSError, RuntimeError, ValueError) as exc:
                    logging.getLogger(__name__).warning(
                        "snapshot maintenance failed (%s)", type(exc).__name__)
                    raise IndexNotReadyError("snapshot maintenance failed; inspect active build") \
                        from None
                print(result)
            else:
                print(migrate_from_chroma() if args.migrate else build_index(args.jsonl))
            return EXIT_OK
        if args.command == "status":
            _print_json(RagEngine().status())
            return EXIT_OK
        if args.command == "warmup":
            _print_json(RagEngine().warmup())
            return EXIT_OK
        return _cmd_models(args)
    except ValidationError as e:
        print(f"Error [VALIDATION_ERROR]: {e}", file=sys.stderr)
        return EXIT_USAGE
    except BasiliskError as e:
        # Code + message, never a traceback.
        print(f"Error [{e.code}]: {e}", file=sys.stderr)
        return exit_code(e)
    except SystemExit as e:  # sub-CLIs (ingest) exit on their own errors
        if e.code is None or isinstance(e.code, int):
            return int(e.code or 0)
        print(e.code, file=sys.stderr)
        return EXIT_FAILURE


def run() -> None:
    """Console-script entry point."""
    raise SystemExit(main())


if __name__ == "__main__":
    run()
