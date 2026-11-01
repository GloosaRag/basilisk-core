# ADR-0003: numpy stays below 2 until a measured upgrade

- **Status:** Accepted (2026-10-25)
- **Date:** 2026-10-25
- **Deciders:** product owner, core maintainers
- **Related:** TZ v2 C1.5; audit CORE-22, CORE-78; AGENTS.md §5, §9

## Context

`numpy>=1.26,<2` was pinned because the `fasttext` package (0.9.3) calls
`np.array(copy=False)`, which numpy 2 rejects. `fasttext` was a direct
dependency described as the language detector's backend, but nothing
imported it: `fast-langdetect` ships its own `fasttext-predict` wheel.
The package also needed a C++ toolchain (built from sdist, `pybind11`),
which slowed every install and the server's Docker build.

## Decision

- `fasttext` (and the unused `model2vec` encoder branch) are removed; the
  pin's original reason is gone.
- The pin itself stays for now. AGENTS.md §9 forbids a numpy major
  upgrade without the user's approval, and the evidence that numpy 2 is
  safe here has not been collected yet.

## Upgrade checklist (when approved)

1. `uv lock --upgrade-package numpy` with `numpy>=1.26,<3`.
2. Full unit suite.
3. Rebuild the index from the same JSONL on numpy 2, then
   `evals/run.py` scoped + all: zero REGRESSION (embeddings may move in the
   last float bits; exact ranking must not change on the golden set).
4. `scripts/eval_lang_gap.py` (fast-langdetect, MarianMT on numpy 2).
5. Server image builds; `test-core` green.

## Consequences

- Installs no longer compile C++ (`uv sync` pulls wheels only).
- numpy 2 is one approved, measured step away instead of blocked.
- **2026-11-01:** the optional `ocr` extra pins
  `opencv-python-headless==4.11.0.86` (`<4.12`) because 4.12+ requires
  `numpy>=2`, which this ADR forbids. No decision change; a numpy 2
  upgrade must also re-check that pin.
