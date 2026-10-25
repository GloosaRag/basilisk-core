# ADR-0002: Domain adapters

- **Status:** Accepted (2026-10-25)
- **Date:** 2026-10-25
- **Deciders:** product owner, core maintainers
- **Related:** ADR-0001 (three-repo split, in ragout-server / ragout-client),
  TZ v2 tasks C2.1, C2.2, C2.3, C2.4, C2.5, D1.1, D1.2; audit CORE-05

## Context

ragout is meant to be a RAG core with domain adapters on top (AGENTS.md §0):
D&D first, then other domains (law, documentation, possibly medicine). Today
the core is a D&D product with the domain baked into the code:

| Where | What is D&D-specific |
|---|---|
| `llm.py` `SYSTEM_PROMPT` | "Dungeon Master's assistant", "keep game terms (Fireball, Advantage)" |
| `decide.py` `intent_question()` | "all races, every spell", "Not about tabletop RPG rules" |
| `decide.py` `matter_question()` | "What kind of rulebook page…", "Game rules: classes, spells, monsters" |
| `retrieve.py` `_KEEP_WORDS` | `{"long", "full"}` (long/short rest, full/half plate) |
| `retrieve.py`, `pipeline.py`, `ask.py` | `system="dnd-5e"` default on 5 retrieval functions, `QueryOptions` and two CLIs |
| `index.py` `_FANOUT_QUERY_LANGS` | query languages fixed to uk/ru/en |
| `ingest.py` | blank/legal page markers in English, CLI writes `sourcebook="srd51"` |

Every new domain would mean editing `retrieve`/`pipeline`/`llm`/`decide` —
exactly what AGENTS.md forbids — and a second domain would fork the code.

Constraint: the value `"dnd-5e"` is stored in the `system` metadata of every
indexed chunk and in all 41 `evals/golden_qa.json` entries. Renaming it means
a re-index and a new baseline, which this change must not require.

## Decision

1. **A domain is a `DomainAdapter` value**, not code paths in the pipeline.
   A frozen dataclass in `ragout.domain` holds everything domain-specific:
   - `id` — stable string, equal to the stored `system` metadata value
     (D&D keeps `"dnd-5e"`, so the existing index and golden set stay valid);
   - `title` (per UI language), `version`;
   - `query_languages` — languages the fan-out translates between;
   - `answer_role` and `answer_style` — the domain parts of the answer
     system prompt; the core inserts its own rules between them (CONTEXT
     only, untrusted text, `Sources:`, "Not found", answer language);
   - `intent_criteria` — label → description for the intent judge
     (the label set `list_all/factual/procedural/out_of_scope/chitchat`
     stays core-owned: the pipeline branches on it);
   - `page_question` and `page_criteria` — question and label → description
     for the page-matter judge (labels `TOC/Title/Index/Content/Blank` stay
     core-owned);
   - `keep_words` — words exempt from stopword removal (BM25);
   - `stopwords` — `off | lexical | all`: which retrieval paths strip
     stopwords (C6.7; default `off`, D&D `all` as measured);
   - `refuse_intents` — subset of `out_of_scope`, `chitchat` answered
     without retrieval when the judge is confident (C8.2; D&D: none);
   - `translation_models` — `{(src, tgt): model id}` on top of the core's
     uk/ru/en MarianMT set, and `language_scripts` — `{lang: script}` for
     languages the core's script table lacks (C7.4): adding a language is
     adapter config; `ragout models pull`, fan-out and stopwords follow;
   - `blank_markers`, `legal_markers` — rule-based page classification;
   - `settings_schema` (JSON Schema object of per-request settings a
     client may offer) and `disclaimer` (licence notice per UI language),
     served by `list_domains()` (D1.6);
   - `text_profile` — `TextProfile(entry_end, bullets, heading_max_chars)`:
     how ingest glues headings to entries and splits lists (C4.9; the
     default reproduces SRD 5.1 ingest byte for byte);
   - `grounding` — `LOOSE | STANDARD | STRICT` (declared now; only the
     current behavior, `LOOSE`, is implemented in this step).

2. **Only what exists today goes into the contract.** Fields for later work
   (`metadata_schema`, `settings_schema` for the UI, citation format,
   parser/chunker hooks, artifacts) are added by amending this ADR when the
   task that needs them lands (C5.1, S4.1, C9.3, C4.12…). No speculative
   hooks without a consumer.

3. **Registry** in `ragout.domain`:
   `get_adapter(id)`, `list_adapters()`, `register(adapter)`.
   Built-ins and plugins are discovered through the entry-point group
   `ragout.adapters`; `register()` exists for tests and embedding. An unknown
   id raises `ValueError` naming the id and the known ones — never a silent
   fallback to D&D.

4. **The D&D adapter lives in the core repo** at `src/ragout/adapters/dnd5e.py`
   and registers through the same entry point as any external adapter. Later
   domains may ship as separate packages.

5. **The domain is explicit.** Retrieval/pipeline functions lose the
   `system="dnd-5e"` default; callers pass the adapter (or its id). The CLIs
   take `--domain`; when omitted they use `RAGOUT_DOMAIN`, else the only
   registered adapter, else fail with the list of choices.
   The `system` metadata key keeps its name until chunk schema v2 (C5.1)
   renames it to `domain` together with the planned re-index.

6. **Invariants stay in the core.** Width invariance, raw query to gate and
   answer, fail-safe stages and honest empties are enforced by core code that
   only *reads* adapter values; an adapter cannot change them.

7. **Flexibility is tested, not promised.**
   - A toy adapter in `tests/` (not D&D) runs retrieval and answer
     assembly end to end with fakes.
   - A CI guard fails if `src/ragout/` outside `adapters/` contains
     D&D vocabulary (`dnd`, `srd`, `spell`, `dungeon`, `fireball`).

## Alternatives considered

- **Config files only (YAML per domain).** Simple, but cannot express the
  future hooks (structure-aware chunkers, citation formatters) and loses type
  checking. Rejected; a dataclass can still be built from YAML later.
- **Domain config in the server database.** Lets admins edit prompts live,
  but splits domain logic across repos, takes evals out of git and breaks
  "one pipeline" for the CLI. Rejected.
- **Rename `system` → `domain` now.** Cleaner, but forces a re-index and a
  new baseline in the same change as a refactor, so a regression could not
  be attributed. Deferred to C5.1.
- **Full contract up front (all hooks from TZ §4.3).** Rejected for now:
  abstractions without consumers tend to be wrong; each is added with the
  task that uses it.

## Consequences

- New domain = new adapter + corpus + golden set; no edits to
  `retrieve`/`pipeline`/`llm`/`decide`, and (with S4.1 / F7.1) none in the
  server or client.
- Public signatures change: `system` defaults disappear (C2.4). Every caller
  is updated in the same change (`codegraph impact`), and the server port
  (S3.1) is designed against the adapter-aware API.
- Behavior for D&D must not change: each migration step is gated by the full
  unittest suite and `evals/run.py` output identical to the pre-change run.

## Amendment 1 (2026-10-25, during step 2)

`answer_prompt` was split into `answer_role` + `answer_style`, and
`page_question` was added. Reason: the old D&D system prompt interleaves
domain text with core rules, and the page judge's question named "rulebook
pages". Splitting lets the core own the grounding rules while the D&D prompt
and Jev questions stay byte-identical (no behavior change, no paid re-runs).

## Migration plan (one commit each, D&D behavior unchanged after every step)

1. `ragout.domain`: `DomainAdapter`, `GroundingPolicy`, registry, toy adapter
   test (C2.1, C2.2).
2. `adapters/dnd5e.py` with today's prompt, criteria, keep-words, languages
   and markers; core modules read them from the adapter (D1.1, C2.3).
3. Remove `system="dnd-5e"` defaults; `--domain` in CLIs (C2.4).
4. Vocabulary guard in CI (C2.5); eval comparison recorded in the commit
   (D1.2).
