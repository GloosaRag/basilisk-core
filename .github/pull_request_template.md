## TZ task

<!-- The TZ v2 id(s) this closes, e.g. "C5.3" — and whether fully or in part. -->
Task: 

## What & why

<!-- One paragraph. Link the PRD / plan task. -->

## Verification (actual runs)

- [ ] `uv run python -m unittest discover -s tests` — tests: …
- [ ] `uv run ruff check .` and `uv run mypy` clean
- [ ] Retrieval / language change: `uv run python evals/run.py` (scoped + all)
      — SAME/BETTER/REGRESSION: … (+ `scripts/eval_lang_gap.py`)
- [ ] Public API (`basilisk.api`) changed → server consumers checked / tagged

## Checklist

- [ ] Not a killed experiment (ARCHITECTURE.md §4/§5)
- [ ] `codegraph impact` run for changed shared symbols
- [ ] No secrets, books, indexes or chunk files in the diff
- [ ] README / TODO / ARCHITECTURE / KNOWN_ISSUES / CHANGELOG / ADR updated
- [ ] Definition of Done (AGENTS.md §12) holds
