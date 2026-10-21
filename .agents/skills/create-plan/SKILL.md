---
name: create-plan
description: Turn an existing ragout PRD (docs/prd/*.md) into a phased task list in Markdown. Phases are independent and each delivers a working, demonstrable result; Phase 1 is a tracer bullet (thinnest end-to-end path). Work inside a phase is test-first with unittest, and every phase ends with a real verification run (CLI, server request, or eval harness). Use when the user asks to plan a PRD or break a feature into tasks.
---

# Generate a Phased Task List from a PRD (ragout)

## Output

- Markdown at `docs/tasks/tasks-<prd-file-name>.md`
- Reader: a coding agent with junior-developer context. Be explicit.

## Hard rules (override everything below)

1. **Cover every requirement.** Read the whole PRD. Build a numbered
   inventory of every functional requirement, acceptance criterion,
   non-functional requirement and constraint. Each maps to ≥1 task. The
   document must contain a **PRD Coverage Map** (requirement → phase → task).
2. **Invent nothing.** Only what the PRD asks. Infrastructure tasks only when
   strictly required. Anything else goes under
   `## Out-of-PRD suggestions (not part of the plan)`, unnumbered.
3. **Incomplete PRD → ask first.** Run the completeness check below. If gaps
   change the plan's shape, ask a short numbered list of questions and wait.
   If the user says "plan with what's there", record assumptions in
   `## Assumptions` at the top.
4. **Test-first, real verification.** Every phase starts with a failing
   unittest. Every phase ends with a verification task that actually runs
   the delivered slice:
   - core/retrieval → `uv run python ask.py "<query>"` or
     `uv run python -m ragout.retrieve "<query>"`, plus
     `uv run python evals/run.py --quiet` with zero REGRESSION;
   - language handling → also `scripts/eval_lang_gap.py`;
   - web → a real request against the running server (`curl` to `/chat`,
     `/chat/stream`, `/search`, `/health`) and a browser flow
     ask → stream → done.
   The operator starts the server; the agent never starts it. If nothing is
   reachable, stop and ask. A phase is not done until verification ran and passed.
5. **Respect the record.** Before planning, read `TODO.md` (don't redo DONE
   work), `ARCHITECTURE.md` §4/§6 (killed experiments — don't plan them
   again without new evidence), `KNOWN_ISSUES.md`. Use
   `codegraph explore "<area>"` and `codegraph impact <symbol>` to find what
   already exists and what a change touches.

## Phase design

- **Independent:** each phase merges and ships alone; none depends on a later one.
- **Working result:** each phase declares **Delivers** (what now works) and
  **Demo** (exact command/URL). "Added a dataclass" is a task, not an outcome.
- **Phase 1 = tracer bullet:** thinnest real path through every layer the
  feature needs (e.g. ingest → index → retrieve → answer), one happy path,
  no polish — but real, not mocked.
- **≤5 tasks per phase**, the last being verification.
- **Backend before UI:** `server.py`/pipeline work and `templates/chat.html`
  work go in separate phases, API first (except the tracer bullet).
- **Fail-safe is part of done:** any new model/detector/provider/gate call has
  a task proving the raw-query fallback still works when it fails.

## Process

1. Read the PRD; build the requirement inventory.
2. Completeness check → ask if needed, wait.
3. Define the tracer bullet.
4. Present phases only (number, name, Delivers, Demo, why independent) +
   coverage map at requirement → phase level. Say: "Phases ready. Reply
   'Go' to generate tasks." **Wait for "Go".**
5. Generate ≤5 test-first tasks per phase; fill the coverage map to task level.
6. List relevant files (tests first).
7. Self-check against the quality list; save.

## Completeness check

Scope / out of scope · who uses it (CLI user, web user, adapter author) ·
data (chunk metadata fields, index manifest, LangMap) · acceptance criteria ·
errors and fallbacks (model missing, provider down, unknown book, unknown
language pair) · external services (Gemini, Groq, Typesafe/Jev, HF Hub) and
key handling (BYOK, `.env`) · web entry point (which UI control / endpoint) ·
persistence (Chroma rebuild needed? chat log JSONL shape?) · evals (new
golden_qa entries? baseline update?) · non-functional (CPU latency, model
download size).

## Test-first order inside a phase

```
X.1 Write failing unittest describing the behavior (fakes for providers,
    translators, detectors — no network, no model downloads)
X.2 Run it; confirm it fails for the right reason
X.3 Minimal code to pass
X.4 Run the full suite: uv run python -m unittest discover -s tests
X.5 Verify the phase for real (Hard rule 4)
```

Never: implement first, then write tests to match.

## Output format

```markdown
# Tasks: <Feature>

Source PRD: `docs/prd/prd-<feature>.md`

## PRD Coverage Map
| # | PRD requirement | Phase | Task(s) |
|---|-----------------|-------|---------|

## Relevant Files
- `tests/test_<area>.py` — unit tests (create first)
- `src/ragout/<module>.py` — implementation
- `evals/golden_qa.json` — new eval entries (if the PRD asks)

### Notes
- Single test file: `uv run python -m unittest tests.test_<area>`
- Tests touched by a change: `git diff --name-only | codegraph affected --stdin`
- Retrieval changes: `uv run python evals/run.py --quiet` → zero REGRESSION
- The PRD is the only source of scope.

## Phase 1 — Tracer bullet: <name>
**Delivers:** …
**Demo:** `uv run python ask.py "…"` → …
**Independent:** …
**PRD requirements covered:** FR-1 (partial)

- [ ] 1.1 Write failing unittest for …

- [ ] 1.5 Verify: run the demo command and the full suite; paste results.

## Out-of-PRD suggestions (not part of the plan)
- …

### AI implementation guidelines
- One phase at a time; never pull work forward.
- One step at a time with user approval for each write/run (AGENTS.md rule 1).
- Test fails → report, propose a fix, ask (AGENTS.md rule 3).
- Commit only when green; report only results you actually saw.
```

## Quality checks before saving

1. Every PRD requirement in the coverage map and in ≥1 task.
2. No invented scope.
3. Gaps asked about or assumptions recorded.
4. Phase 1 is a real end-to-end tracer bullet.
5. Phases independent; each delivers something demonstrable.
6. ≤5 tasks per phase including verification.
7. Every phase opens with a failing test.
8. Verification commands are concrete and runnable; none starts the server.
9. Fail-safe fallback covered for every new external/model call.
10. Nothing from ARCHITECTURE.md §4/§6 re-planned without new evidence.
