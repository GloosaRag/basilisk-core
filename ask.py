"""Ask the basilisk RAG from the terminal — kept for old commands.

Same as `basilisk ask` (basilisk/cli.py):
  uv run python ask.py "Що вміє чаклун дикої магії?" [--provider groq] [--jev]
"""

import sys

# parse_books_arg / _positive_int: re-exported for code that imported them
# from ask.py before the unified CLI.
from basilisk.cli import _positive_int, main, parse_books_arg  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main(["ask", *sys.argv[1:]]))
