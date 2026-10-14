# Ragoût (ragout)

Universal local RAG for tabletop RPG rulebooks (D&D and more).
Books in English and Russian (SRD 5.1 + RU Player's Handbook), answers in the query language. No GPU: local embeddings, LLM via free cloud (BYOK).

## Quickstart (Step 0)
```bash
uv python pin 3.11
uv sync
cp .env.example .env   # paste GEMINI_API_KEY / GROQ_API_KEY / TYPESAFE_API_KEY
uv run python -c "import pymupdf, chromadb, sentence_transformers; print('ok')"
```

## Layout
- `ask.py` — main CLI: question -> answer (`--books`, `--jev`, `--vec`, `--per-book`, ...)
- `src/ragout/ingest.py` — PDF -> `data/processed/*.jsonl` (clean, chunk, tag)
- `src/ragout/index.py` — JSONL -> Chroma (`data/index/chroma/` + `meta.json`)
- `src/ragout/retrieve.py` — search / hybrid / per-book + debug CLI
- `src/ragout/llm.py` — Gemini / Groq providers + answer builder
- `src/ragout/decide.py` — Jev gate, intent router, page-matter scan
- `evals/golden_qa.json` — 27 eval entries (UA/EN/RU)
- `evals/run.py` + `evals/baseline.json` — retrieval harness, no LLM calls
- `scratch/` — throwaway probes (gitignored, never committed)

## Workflow
0. Env -> 1. books into `data/raw/` -> 2. ingest -> 3. index ->
4. retrieve (no LLM!) -> 5. generate -> 6. web chat (planned) -> 7. second system (planned)

## Known Issues
MVP limitations that affect retrieval quality: see `KNOWN_ISSUES.md`.
