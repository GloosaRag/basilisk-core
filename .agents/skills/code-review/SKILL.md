---
name: code-review
description: Request an independent code review of a finished change in basilisk by dispatching a read-only reviewer subagent with a crafted brief (not the session history). Use after completing a task or feature, before opening or merging a PR, or when stuck and a fresh look would help.
---

# Code Review (basilisk)

Dispatch a reviewer subagent so the diff and its evaluation live in the
reviewer's context; only the findings come back.

## When

- **Mandatory:** before a PR to `main`; after a change to retrieval, language
  handling, the pipeline shared by CLI and server, or key handling.
- **Useful:** when stuck; before a refactor (baseline); after a hard bug fix.

## How

1. Pin the range:
   ```bash
   BASE_SHA=$(git merge-base origin/main HEAD)
   HEAD_SHA=$(git rev-parse HEAD)
   ```
2. Collect evidence the reviewer cannot regenerate cheaply:
   - unit tests: `uv run python -m unittest discover -s tests` (count + result)
   - retrieval changes: `uv run python evals/run.py --quiet` summary
   - language changes: `scripts/eval_lang_gap.py` output
   - blast radius: `codegraph impact <symbol>` for each changed public symbol
3. Dispatch a **read-only** subagent (`subagent_type: "Explore"` — it has no
   Edit/Write, so it cannot "fix" things on its own) with the template in
   [code-reviewer.md](code-reviewer.md). Fill every placeholder.
4. Act on the result:
   - Critical → fix now (with user approval, AGENTS.md rule 1).
   - Important → fix before the next step.
   - Minor → note in the PR or `KNOWN_ISSUES.md`.
   - Reviewer wrong → push back with code or test evidence.

## Red flags

- Skipping review because "it's small".
- Proceeding with an unfixed Critical/Important issue.
- Passing the whole session history instead of a brief.
- Reporting tests or evals as passing without having run them.
