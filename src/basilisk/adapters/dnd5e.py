"""D&D 5e adapter (domain #1): SRD 5.1 EN + RU Player's Handbook.

Every value here used to be a constant inside the core (llm.SYSTEM_PROMPT,
decide.intent_question/matter_question, retrieve._KEEP_WORDS,
index._FANOUT_QUERY_LANGS, ingest markers). Copied verbatim so prompts and
Jev questions stay byte-identical: the id equals the `system` value stored
in every indexed chunk and in evals/golden_qa.json.
"""

from __future__ import annotations

from basilisk.domain import DomainAdapter, GroundingPolicy, StopwordPolicy

ADAPTER = DomainAdapter(
    id="dnd-5e",
    title={"en": "D&D 5e rules", "uk": "Правила D&D 5e",
           "ru": "Правила D&D 5e"},
    version="1",
    query_languages=("uk", "ru", "en"),
    answer_role="You are a Dungeon Master's assistant.",
    answer_style=(
        "Keep game terms (e.g. Fireball, Advantage) in English, adding a "
        "translation\nin parentheses when answering in a language other "
        "than English.\n"),
    intent_criteria={
        "list_all": "Asks to enumerate multiple items of a kind "
                    "(all races, every spell, each class, full list)",
        "factual": "Asks for one specific fact, number, cost, or rule detail",
        "procedural": "Asks how something works, step by step",
        "out_of_scope": "Not about tabletop RPG rules at all "
                        "(weather, politics, general knowledge)",
        "chitchat": "Greeting, thanks, or meta-talk — no rules question asked",
    },
    page_question="What kind of rulebook page is this?",
    page_criteria={
        "TOC": "Table of contents: section names with page numbers, no rules",
        "Title": "Cover, credits, legal, imprint, ads — front/back matter, "
                 "no rules",
        "Index": "Alphabetical term index with page numbers, no rules",
        "Content": "Game rules: classes, spells, monsters, mechanics, examples",
        "Blank": "Empty or near-empty page (placeholder text only)",
    },
    # Stopwordsiso eats these, but evals need the long/short rest and
    # full/half plate contrasts. Measured, not guessed.
    keep_words=frozenset({"long", "full"}),
    # Measured (C6.7, 2026-10-25): keeping stopwords in the vector query
    # moved the golden set SAME 30 / BETTER 3 / REGRESSION 2 ("Які раси
    # доступні…", "List all races") — so D&D strips on both paths.
    stopwords=StopwordPolicy.ALL,
    # out_of_scope/chitchat are detected but answered normally: measured
    # false positives would refuse valid rules questions (ARCHITECTURE §2).
    refuse_intents=frozenset(),
    blank_markers=("intentionally left blank",),
    legal_markers=("legal information", "creative commons",
                   "all rights reserved", "copyright", "isbn", "©",
                   "все права защищены", "усі права захищені"),
    grounding=GroundingPolicy.LOOSE,
    # What a client may let the user set for D&D (D1.6). An `edition`
    # setting arrives with SRD 5.2 (D1.3): chunks carry no edition yet,
    # and a setting that filters nothing would mislead.
    settings_schema={
        "type": "object",
        "properties": {
            "sources": {"type": "array", "items": {"type": "string"},
                        "description": "Books to search; omit for all, "
                                       "[] for none."},
            "content_only": {"type": "boolean", "default": False,
                             "description": "Skip front matter, TOC and index."},
            "k": {"type": "integer", "minimum": 1, "maximum": 50,
                  "description": "Passages per answer; default by intent "
                                 "(5, lists 15)."},
        },
        "additionalProperties": False,
    },
    disclaimer={
        "en": "Rules text: System Reference Document 5.1 by Wizards of the "
              "Coast, CC-BY-4.0. Books you add yourself are your "
              "responsibility. Not affiliated with Wizards of the Coast.",
        "uk": "Тексти правил: System Reference Document 5.1 від Wizards of "
              "the Coast, CC-BY-4.0. За книги, які ви додаєте самі, "
              "відповідаєте ви. Проєкт не пов'язаний з Wizards of the Coast.",
        "ru": "Тексты правил: System Reference Document 5.1 от Wizards of "
              "the Coast, CC-BY-4.0. За книги, которые вы добавляете сами, "
              "отвечаете вы. Проект не связан с Wizards of the Coast.",
    },
)
