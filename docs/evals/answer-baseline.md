# Answer baseline L1 — protocol

`evals/answers.py` replays a committed fixture offline. It does not run
retrieval per PR, does not call a provider, and does not load translation
models. A recorded answer is valid only for the exact prompt, model and
context it was produced from.

## Fixture

`evals/answer_baseline.json` (version 1):

```json
{
  "version": 1,
  "run": {
    "recorded_at": "...",
    "provider": "gemini",
    "model": "gemini-3.5-flash-lite",
    "temperature": 0.0,
    "seed": null,
    "corpus": {"books": ["srd51.jsonl"], "model": "...", "count": 2643,
               "build": "...", "corpus_revision": "...",
               "content_hash": "..."},
    "prompt_set_sha256": "..."
  },
  "entries": {
    "g001": {
      "prompt_sha256": "<sha256(system, user, model)>",
      "answer": "...",
      "used_ids": ["srd51-p..."],
      "source": "provider",
      "model": "gemini-3.5-flash-lite",
      "provider": "gemini"
    }
  }
}
```

- `key` is the exact prompt + model identity. A prompt-template, model or
  context change is a miss, never a stale pass.
- `used_ids` are the carried chunk ids. Replay loads those rows from the
  local index and rebuilds the prompt, so L1 is deterministic even when
  retrieval or MarianMT is nondeterministic. Retrieved passages are not
  stored in the fixture.
- A local refusal stores `source: "local-refusal"`, an empty `used_ids`
  and an empty model/provider; its key includes the refusal wording.
- `run.corpus` is checked against the served index (books, model, count and `content_hash`).
  A different corpus exits 2 before a single entry is judged.
- Run metadata and the prompt-set hash are written with every new answer,
  so an interrupted paid run still has correct provenance.

## Checks

| Check | Meaning | Gate |
|---|---|---|
| `citations_ok` | every `[book, p.N]` resolves to a carried passage; an answered entry cites at least one. A refusal is `None`, never a citation pass. | yes, 95% of answered entries |
| `refusal_no_invented_citation` | a refusal carries no invalid marker | gate (T02) |
| `refusal_ok` | a negative entry emits the machine refusal | yes, 100% |
| `unexpected_refusal` | an answer/compare/false-premise entry refuses | gate in T02 |
| `lang_ok` | answer language equals the requested language | reported |
| `needles_ok` | every `answer_needles` substring is present | reported |
| `correction_ok` | a false premise gets the correction | reported |
| `stale` / `uncached` | the fixture is missing or does not match this prompt/context | blocks PASS |

A refusal on an entry that expects an answer is not a citation pass:
`citations_ok` is `None` there, so the citation rate is computed over
answered entries only. Needles, language and corrections are reported, not
gated here: their phrasing depends on the answer language. Per-class
thresholds and the separate retrieval/answer/access gate belong to
P03.M04.S01.T02.

## Commands

```bash
# offline replay (no provider, no retrieval, no paid call)
uv run python evals/answers.py --quiet --report docs/reports/answer-baseline.json

# paid recording: only cache misses call the provider; 5s keeps the free
# tier under its tokens-per-minute limit
uv run python evals/answers.py --record --provider gemini --delay 5
```

## Update rules

Record only after an intended model, prompt or corpus change. The fixture
is versioned by git; do not edit answers or keys by hand. A new corpus
requires a new `--record` run, otherwise replay exits 2. The absolute
thresholds are unchanged from TZ §1.4; a real failure is reported, never
tuned away.
