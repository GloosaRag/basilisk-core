---
name: git-commit
description: 'Create a git commit in basilisk with a Conventional Commits message derived from the actual diff: detect type and scope, stage files deliberately, never commit secrets or data. Use when the user asks to commit, create a commit, or mentions "/commit".'
license: MIT
allowed-tools: Bash
---

# Git Commit with Conventional Commits (basilisk)

Commit only when the user asked for it (AGENTS.md rule 1). Never on `main`.
Tasks land on `development` — directly when the user asked for that, else
via a topic branch from `development` (docs/branching.md). Put the TZ task
id in the message: it feeds the release CHANGELOG.

## Format

```
<type>(<scope>): <description>

[optional body: why, measured numbers]

[optional footer(s)]
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`,
`ci`, `chore`, `revert`. Breaking change: `feat!:` or a `BREAKING CHANGE:` footer.

Scopes used in this repo: `ingest`, `index`, `retrieve`, `translate`,
`decide`, `llm`, `pipeline`, `evals`, `cli`,
`agents` (agent setup: CLAUDE.md/AGENTS.md/skills/hooks), `docs`.

## Workflow

1. Inspect:
   ```bash
   git status --porcelain
   git diff --staged   # or: git diff
   ```
2. Stage by explicit path. Group one logical change per commit.
   **Never stage:** `.env`, API keys, `data/raw/*.pdf`, `data/processed/`,
   `data/index/`, `*.jsonl` chat logs, `scratch/`, `.codegraph/codegraph.db`.
3. Write the message from the diff: imperative mood, ≤72-char subject.
   For retrieval/language changes put the measured numbers in the body
   (`evals/run.py`: SAME/BETTER/REGRESSION, PASS/FAIL counts).
4. Commit with a heredoc:
   ```bash
   git commit -m "$(cat <<'EOF'
   fix(retrieve): guard empty BM25 pool on unknown book

   evals/run.py: 28/7/6, zero regressions.
   EOF
   )"
   ```

## Safety

- The pre-commit gate (`.githooks/pre-commit`) runs py_compile + the full
  unittest suite. If it fails: report the failure, propose a fix, wait for
  approval (AGENTS.md rule 3). Never `--no-verify` unless the user asks.
- If a hook fails, fix and create a NEW commit — do not amend.
- Never change git config, force-push, or hard-reset without an explicit request.
