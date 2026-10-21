# Ragoût (ragout)

Local multilingual RAG over tabletop RPG rulebooks. Ask in Ukrainian, Russian, or English — get grounded answers with page sources from English and Russian books. Runs on CPU, no GPU needed; generation via free cloud LLMs with your own keys (BYOK).

Status: working CLI + web chat. Retrieval core is measured and stable (41 eval queries, 184 unit tests, zero-regression harness). Web UI works but is visually unfinished.

## Why this exists

Rulebooks live in one language, questions come in another. A Ukrainian player asks «Які підкласи є у жерця?» against a Russian handbook — a plain multilingual encoder misses it (measured: 0/4 recall). This project fixes that with query translation fan-out: the query is translated into each book's language before embedding retrieval, with equal candidate split and round-robin merge. Measured result: UA cleric-subclass recall **0/4 → 4/4**, no regressions on the golden set.

Doctrine: *translation is precision, multilingual embeddings are the recall floor.* Chunks stay native-language in one mixed index, so the encoder stays multilingual.

## Quickstart (first answer in ~10 minutes)

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.11 (pinned via `.python-version`), ~3 GB free disk for one-time model downloads (cached in `~/.cache/huggingface` afterwards).

```bash
uv sync
cp .env.example .env   # paste GEMINI_API_KEY (aistudio.google.com) and/or GROQ_API_KEY (console.groq.com); TYPESAFE_API_KEY (typesafe.ai) only for --jev
```

Books are **not** in the repo (copyright). Get them yourself and build the index:

```bash
# 1. Drop native-digital PDFs into data/raw/ (SRD 5.1 is free; RU Player's Handbook is commercial)
# 2. PDF -> JSONL chunks
uv run python -m ragout.ingest data/raw/YourBook.pdf
# 3. JSONL -> embeddings -> Chroma (few minutes; translation models pre-warm on first use)
uv run python -m ragout.index data/processed/yourbook.jsonl
# 4. Ask
uv run python ask.py "Які підкласи є у жерця?"
```

Or open the web chat:

```bash
uv run python -m ragout.server   # http://127.0.0.1:8000 (pre-warms translation models at boot, ~30s first time)
```

## How it works

```
PDF -> ingest (clean, chunk 800/120, page-type tags)
  -> index (multilingual-e5-small embeddings -> Chroma, LangMap: book -> language)
  -> retrieve: intent route -> translate query per book language (MarianMT, direct pairs, no pivot)
     -> equal-split vector search + BM25 RRF fusion, round-robin merge
  -> [optional] Jev passage gate (hosted discriminator, --jev)
  -> answer (Gemini / Groq, temperature=0, Sources: [book, p.N])
```

Key decisions (see `ARCHITECTURE.md` for numbers behind each):

- **Exact numpy cosine serving, not ANN.** Chroma HNSW went blind three times (true 0.83-cosine neighbors absent even from top-50); at 5k vectors exact search costs milliseconds. Chroma stays as store + filter + persistence.
- **Translation fan-out, width-invariant.** Per-language `k` splits sum to the same width, so the Jev gate never sees more candidates regardless of language count. Jev and the answer prompt always get the raw query.
- **Fail-safe everywhere.** Missing translation model, dead detector, gate error → raw-query path. The system degrades, never crashes.
- **Killed with measurements, not opinions:** ANN serving, Argos pivot translation, NLLB-CT2, section breadcrumbs, smaller chunks — each has a why+numbers entry in `ARCHITECTURE.md` §4/§6. Don't retry blindly.

## Usage

CLI (full pipeline, best for evals):

```bash
uv run python ask.py "How does grapple work?" --books srd51 --provider groq
uv run python ask.py "Які раси доступні?" --jev --per-book   # Jev gate + cross-book coverage
uv run python ask.py "..." --vec        # vector-only (lists) | --hybrid via fanout default
uv run python ask.py "..." --no-intent --content-only --gate-k 10 --k 5
```

Web: `uv run python -m ragout.server` — chat + chunks expander + debug panel (detected language, intent, gate decisions); keys via sidebar (localStorage) or server `.env`.

Retrieval debug without LLM: `uv run python -m ragout.retrieve "query" --k 5 [--hybrid]`.

## Evals & tests (the culture of this repo)

- `evals/golden_qa.json` — **41 queries** (UA/EN/RU: factual, procedural, lists with min_recall, false-premise, negatives, garbage, cross-book). Every change is measured against it.
- `evals/run.py` — $0 retrieval harness: needles hit/rank + SAME/BETTER/REGRESSION vs `evals/baseline.json`.
- `scripts/eval_lang_gap.py`, `scripts/eval_translation.py` — language-gap diagnostics.
- `uv run python -m unittest discover -s tests` — **184 tests**, must stay green. Rule: fix nothing silently — report failures first.

## Project layout

- `ask.py` — CLI (thin wrapper over the pipeline)
- `src/ragout/pipeline.py` — shared pipeline (CLI + server reuse it, behavior identical)
- `src/ragout/ingest.py` — PDF → JSONL · `index.py` — JSONL → Chroma · `retrieve.py` — search/hybrid/fan-out
- `src/ragout/translate.py` — MarianMT direct pairs behind a `Translator` protocol
- `src/ragout/decide.py` — Jev intent + passage gate + matter scan
- `src/ragout/llm.py` — Gemini/Groq providers · `server.py` — FastAPI + SSE · `chatlog.py` — JSONL chat artifact
- `templates/chat.html` — single-template UI (htmx/Alpine, Tailwind CDN)
- `TODO.md` — roadmap (done steps + next) · `ARCHITECTURE.md` — decisions with numbers · `KNOWN_ISSUES.md` — honest limits

## Known issues

Honest list of what the MVP doesn't handle (headers as text, tables flattened, no uploads UI, list recall, …): see `KNOWN_ISSUES.md`.

## Contributing (two-person rules)

- Branches per feature, PRs with: what changed + eval/harness numbers + tests green (`unittest discover`, no regressions on `evals/run.py`).
- Review checklist: functionality, quality, security (keys never logged), testing, performance — see `.opencode/context/core/workflows/code-review.md` if you use OpenCode.
- `.opencode/` holds the AI-agent setup (subagents, skills, context). `AGENTS.md` in repo root documents the agent workflow for any tool (Codex, Claude).
- Big architectural moves get a decision entry (context → decision → alternatives → impact), same shape as `ARCHITECTURE.md`.
