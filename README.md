# Ragoût (ragout)

Local multilingual **RAG core engine** with domain adaptations on top. The core handles the hard parts once — ingestion, indexing, cross-language retrieval, passage gating, grounded generation — and each domain (tabletop RPGs, medicine, law, docs) plugs in as an adapter: its books, its chunking rules, its grounding policy, its evals.

**Adapter #1 (reference implementation): D&D.** Ask in Ukrainian, Russian, or English — get grounded answers with page sources from English and Russian rulebooks. Runs on CPU, no GPU needed; generation via free cloud LLMs with your own keys (BYOK).

Status: core pipeline + web chat working. Retrieval core is measured and stable (41 eval queries, 225 unit tests, zero-regression harness). Web UI works but is visually unfinished.

## Why a core, not another chatbot

Every domain RAG rebuilds the same plumbing: chunking, embeddings, hybrid search, language mismatch, hallucinating generators. Ragoût builds it once, with two properties most setups lack:

1. **Cross-language retrieval that actually works.** A Ukrainian question against a Russian book («Які підкласи є у жерця?») missed everything with a plain multilingual encoder (measured: 0/4 recall). Query translation fan-out — translate the query into each book's language before embedding, equal candidate split, round-robin merge — brought it to **4/4** with no regressions. Doctrine: *translation is precision, multilingual embeddings are the recall floor.*
2. **Grounded by construction.** Exact (not approximate) vector serving, optional Jev passage gate, temperature-0 generation with `Sources: [book, p.N]`, honest `Not found` instead of invented answers. Fail-safe everywhere: missing model, dead detector, gate error → raw-query path. The system degrades, never crashes.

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
- **Killed with measurements, not opinions:** ANN serving, Argos pivot translation, NLLB-CT2, section breadcrumbs, smaller chunks — each has a why+numbers entry in `ARCHITECTURE.md` §4/§6. Don't retry blindly.

## Quickstart (first answer in ~10 minutes)

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.11 (pinned via `.python-version`), ~3 GB free disk for one-time model downloads (cached in `~/.cache/huggingface` afterwards).

```bash
uv sync
cp .env.example .env   # paste GEMINI_API_KEY (aistudio.google.com) and/or GROQ_API_KEY (console.groq.com); TYPESAFE_API_KEY (typesafe.ai) only for --jev
```

Books are **not** in the repo (copyright). For the D&D adapter, get them yourself and build the index:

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
- `uv run python -m unittest discover -s tests` — **225 tests**, must stay green. Rule: fix nothing silently — report failures first.

## Project layout

- `ask.py` — CLI (thin wrapper over the pipeline)
- `src/ragout/pipeline.py` — shared pipeline (CLI + server reuse it, behavior identical)
- `src/ragout/ingest.py` — PDF → JSONL · `index.py` — JSONL → Chroma · `retrieve.py` — search/hybrid/fan-out
- `src/ragout/translate.py` — MarianMT direct pairs behind a `Translator` protocol
- `src/ragout/decide.py` — Jev intent + passage gate + matter scan
- `src/ragout/llm.py` — Gemini/Groq providers · `server.py` — FastAPI + SSE · `chatlog.py` — JSONL chat artifact
- `templates/chat.html` — single-template UI (htmx/Alpine, Tailwind CDN)
- `TODO.md` — roadmap (done steps + next) · `ARCHITECTURE.md` — decisions with numbers · `KNOWN_ISSUES.md` — honest limits

## Roadmap: core → domain packs

- **Now:** core hardening (web UX, uploads flow, answer harness) on the D&D adapter.
- **Next adapters:** medical (STRICT grounding: supported-claim checks, abstain-first), legal/contracts, project docs. Each reuses the core; each brings its own books, chunking rules, grounding policy, and golden evals.
- **Later:** domain-pack distribution (install a pack, get pipeline + evals + prompts), second-system adapters.

## Known issues

Honest list of what the MVP doesn't handle (headers as text, tables flattened, no uploads UI, list recall, …): see `KNOWN_ISSUES.md`.

## Contributing (two-person rules)

- Branches: `feature|fix|chore|hotfix|ci/<slug>` from `main` → PR into `development`; releases via `release/prod-vX.Y.Z` → `main` (`docs/branching.md`).
- PRs with: what changed + eval/harness numbers + tests green (`unittest discover`, no regressions on `evals/run.py`).
- Review checklist: functionality, quality, security (keys never logged), testing, performance — the `code-review` skill (`.agents/skills/code-review/`) encodes it for agents.
- Big architectural moves get a decision entry (context → decision → alternatives → impact), same shape as `ARCHITECTURE.md`.

### AI-agent setup

- `AGENTS.md` — rules for every coding agent (Codex, OpenCode, Claude). `CLAUDE.md` imports it and adds Claude Code specifics (subagents, skills, hooks).
- `.agents/skills/` — shared skills: `prd`, `create-plan`, `code-review`, `git-commit`, `caveman*`. `.claude/skills/` symlinks to them; `.claude/settings.json` holds the shared allow-list and hooks.
- **codegraph** (code knowledge graph, CLI only — no MCP): `npm i -g @colbymchenry/codegraph`, then `codegraph init` once per clone. Agents start with `codegraph explore "<question>"` and run `codegraph impact <symbol>` before changing shared code. The index lives in `.codegraph/` (not committed); `codegraph.json` keeps skills out of it.
- **Git hooks:** `git config core.hooksPath .githooks` once per clone. `pre-commit` blocks commits unless staged `.py` files compile and the unittest suite is green; `post-checkout`/`post-merge` resync codegraph.
- `.opencode/` (gitignored) is the maintainer's local OpenCode environment.
