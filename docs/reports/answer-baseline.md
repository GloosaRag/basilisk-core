# Answer baseline L1 — first recorded run (P03.M04.S01.T01)

2026-11-03. Fixture `evals/answer_baseline.json`; numeric report
[answer-baseline.json](answer-baseline.json). This is the first recorded
answer baseline: it exists to expose the current answer, citation, refusal
and false-premise behaviour, not to certify it.

## What was measured

| | |
|---|---|
| Corpus | SRD 5.1 only — the corpus the Eval workflow can reproduce (`2643` chunks) |
| Index build | `20261103T194335-33dc81`, `corpus_revision cd2b2e7a…` |
| Encoder | `intfloat/multilingual-e5-small` |
| Provider / model | `gemini` / `gemini-3.5-flash-lite` |
| Sampling | `temperature 0.0`, `seed: null` (the provider exposes no seed) |
| Checklist | 41 golden entries, 39 checked; 2 `garbage` entries are skipped by design |
| Offline replay | loads `used_ids` from the index; no retrieval, no MT, no provider |

The RU handbook is copyrighted and absent from CI. The committed fixture is
therefore the SRD-only run; RU entries record the honest refusal the pipeline
produces when that book is not indexed. This is not an RU-quality claim.

## Observed result

| Metric | Value | Gate | Verdict |
|---|---:|---:|---|
| Citation validity (answered entries) | 0.739 | ≥ 0.95 | FAIL |
| Refusals without invented citations | 1.000 | 100% | PASS |
| Honest refusals (negatives) | 0.833 | 100% | FAIL |
| Unexpected refusals (answer/compare/false premise) | 0.333 | gate (T02) | visible |
| Answer language | 0.743 | report-only | visible |
| Answer needles | 0.607 | report-only | visible |
| False-premise corrections | 0.200 | report-only | visible |
| Recorded / stale / missing | 39 / 0 / 0 | complete | PASS |

Two consecutive offline replays produced the identical summary. The fixture
is complete; the thresholds genuinely fail.

## Failure analysis

**Citation validity (5 entries).**
- `g025` cites `[Player's Handbook, p. 145]` — a display name, not the
  indexed source id `srd51`.
- `g030` ends without any `Sources:` marker.
- `g035` `[srd51, p. 35, 52]`, `g036` `[srd51, p. 55-57, 12]` and `g038`
  `[srd51, p.103, 230]` use multi-page/range markers that the current
  `citations.MARKER` does not parse. These three are a parser limitation,
  not invented citations; the marker parser is deliberately unchanged here.

**Honest refusals (1 negative).** `g041` answers in Ukrainian with
"Інформацію … не знайдено", which `says_not_found` does not recognise as the
machine refusal. The refusal is honest; the detector is English-centric.

**False premise (4 of 5).** `g010`, `g023` and `g039` refuse instead of
correcting the premise; `g038` refuses the necromancy premise but without a
valid citation. Only `g011` (long-rest Hit Dice) corrects.

**Language.** Negative and RU entries often receive an English
"Not found in [sourcebook]" (or a placeholder `[sourcebook]` marker) when the
RU source is absent. This is a real language/refusal-template gap, not a
missing fixture.

**Unexpected refusals (11 of 33 non-negative entries; 8 of 28 excluding false premise).**
Most are RU questions refused because the RU handbook is not in the CI
corpus; `g017` (cross-book sorcerer subclasses) and `g010`/`g023` are
SRD-only retrieval/false-premise gaps. These are reported, not gated, until
the per-class matrix in P03.M04.S01.T02.

**Needles.** `g008`/`g021` list fewer races than the golden set requires
(`Elf` is missing); `g017` refuses instead of comparing books; `g034`
misses the expected Magic Missile detail. The needles are the same facts the
retrieval golden already expects; they were not relaxed to fit the answers.

## Reproduce

```bash
BASILISK_DATA_DIR="$PWD/scratch/srd-data" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BASILISK_TORCH_THREADS=2 \
uv run python evals/answers.py --quiet --report docs/reports/answer-baseline.json
```

Recording is manual and paid; see `docs/evals/answer-baseline.md`.
