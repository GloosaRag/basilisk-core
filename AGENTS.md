# AGENTS.md — AI-agent workflow for ragout

Read this before writing code with any agent (Codex, Claude, OpenCode). The `.opencode/` setup is the maintainer's local environment (gitignored); this file is the portable subset.

## What this is

Local multilingual RAG over TTRPG rulebooks (see `README.md`). Python 3.11, uv-managed. Core pipeline: ingest → index (Chroma) → retrieve (fan-out + hybrid) → [Jev gate] → answer (Gemini/Groq).

## Rules (non-negotiable)

1. **Approval gate.** Never write/edit/run shell without explicit user approval for that step. Reads (list, grep, read) are always fine.
2. **Incremental execution.** One step at a time; validate each (py_compile, unit tests) before the next. Never implement a whole plan at once.
3. **Stop on failure.** Test/build errors → REPORT the error, propose a fix, REQUEST approval. Never auto-fix, never silently retry.
4. **Fail-safe preserved.** Every fallback path (raw query on translation/detector/gate failure) must keep working. Core pipeline behavior is identical for CLI and server.
5. **No secrets in code, logs, or chat artifacts.** API keys via `.env` (gitignored) or request-scoped BYOK only. Never print them.

## Before coding, read

- `README.md` — what/why, commands, layout
- `ARCHITECTURE.md` — decisions with numbers; §4/§6 list killed experiments (do not retry blindly)
- `TODO.md` — done steps + what's next (don't redo DONE work)
- `KNOWN_ISSUES.md` — honest limits; check if your task touches one

## Commands

```bash
uv sync                                        # install
uv run python -m unittest discover -s tests    # full suite — must stay green (184 tests)
uv run python ask.py "..." [--jev]             # CLI pipeline
uv run python -m ragout.server                 # web UI :8000 (pre-warms translation models, ~30s first boot)
uv run python evals/run.py [--quiet]           # $0 retrieval harness vs baseline (SAME/BETTER/REGRESSION)
```

## Working agreements

- Small, pure functions; explicit dependencies (DI for testability); no god modules.
- Retrieval changes: re-run `evals/run.py` and confirm zero regressions; language changes: re-run `scripts/eval_lang_gap.py`.
- Web changes: verify in a real browser flow (ask → stream → done), not just unit fixtures.
- PRs: branch per feature; describe what + eval/test numbers; keep `README/TODO/ARCHITECTURE/KNOWN_ISSUES` accurate when behavior changes.
