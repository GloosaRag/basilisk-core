# Ragoût (ragout)

Universal local RAG for tabletop RPG rulebooks (D&D, Cyberpunk RED, ...).
Books in English, answers in the query language. No GPU: local embeddings, LLM via free cloud (BYOK).

## Quickstart (Step 0)
```bash
uv python pin 3.11
uv sync
cp .env.example .env   # paste GEMINI_API_KEY / GROQ_API_KEY
uv run python -c "import fitz, chromadb, sentence_transformers; print('ok')"
```

## Layout
- `src/ragout/ingest.py` — Step 2: PDF -> `data/processed/*.jsonl`
- `src/ragout/index.py` — Step 3: JSONL -> Chroma (`data/index/chroma/`)
- `src/ragout/retrieve.py` — Step 4: `python -m ragout.retrieve "how does grapple work?"`
- `src/ragout/llm.py` — Step 5: Gemini / Groq providers
- `src/ragout/app.py` — Step 6: `streamlit run src/ragout/app.py`
- `evals/golden_qa.json` — Step 7: manual eval set

## Workflow
0. Env -> 1. SRD 5.1 into `data/raw/` -> 2. ingest -> 3. index ->
4. retrieve (no LLM!) -> 5. generate -> 6. web chat -> 7. second system

## Known Issues
MVP limitations that affect retrieval quality: see `KNOWN_ISSUES.md`.
