# Ragoût (ragout)

Універсальний локальний RAG для настільних RPG-рулбуків (D&D, Cyberpunk RED, ...).
Книги — англійською, відповіді — українською. Без GPU: ембедінги локально, LLM через безкоштовний cloud (BYOK).

## Швидкий старт (Крок 0)
```bash
uv python pin 3.11
uv sync
cp .env.example .env   # встав GEMINI_API_KEY / GROQ_API_KEY
uv run python -c "import fitz, chromadb, sentence_transformers; print('ok')"
```

## Структура
- `src/ragout/ingest.py` — Крок 2: PDF -> `data/processed/*.jsonl`
- `src/ragout/index.py` — Крок 3: JSONL -> Chroma (`data/index/chroma/`)
- `src/ragout/retrieve.py` — Крок 4: `python -m ragout.retrieve "як працює grapple?"`
- `src/ragout/llm.py` — Крок 5: Gemini / Groq провайдери
- `src/ragout/app.py` — Крок 6: `streamlit run src/ragout/app.py`
- `evals/golden_qa.json` — Крок 7: ручний eval-сет

## Порядок роботи
0. Оточення -> 1. SRD 5.1 в `data/raw/` -> 2. ingest -> 3. index ->
4. retrieve (без LLM!) -> 5. generate -> 6. веб-чат -> 7. друга система
