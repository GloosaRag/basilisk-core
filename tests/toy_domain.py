"""A deliberately non-D&D adapter for tests (ADR-0002 flexibility check).

Product documentation, English only: if any core code still assumes D&D,
tests built on this adapter are where it shows up.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk.domain import DomainAdapter, GroundingPolicy

TOY = DomainAdapter(
    id="toy-docs",
    title={"en": "Toy product docs", "uk": "Тестова документація"},
    version="1",
    query_languages=("en",),
    answer_role="You answer questions about the Toy product manual.",
    answer_style="Quote setting names exactly as written.\n",
    intent_criteria={
        "list_all": "Asks to list every option, setting or command",
        "factual": "Asks for one value, limit or default",
        "procedural": "Asks how to configure or do something",
        "out_of_scope": "Not about the Toy product",
        "chitchat": "Greeting or thanks, no question",
    },
    page_question="What kind of manual page is this?",
    page_criteria={
        "TOC": "Contents page", "Title": "Cover or legal page",
        "Index": "Keyword index", "Content": "Manual text",
        "Blank": "Empty page",
    },
    keep_words=frozenset({"Not"}),
    blank_markers=("This page left blank",),
    grounding=GroundingPolicy.STANDARD,
)
