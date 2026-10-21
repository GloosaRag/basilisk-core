"""Step 6.1 — RAGOUT web backend (FastAPI + SSE).

Thin HTTP layer over the shared pipeline (ragout.pipeline): intent ->
width -> fanout_search(mode_fn) -> gate -> answer. Zero retrieval logic
lives here — run_query()/retrieve() own the width-invariant + fail-safe
behavior, identical to the CLI. Core (retrieve/llm/decide/index) is only
called, never duplicated or modified.

Endpoints: GET / (chat UI), GET /health, POST /chat, POST /search,
POST /chat/stream (SSE token/done/error via fastapi.sse).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone

import anyio.to_thread
from dotenv import load_dotenv
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from .llm import GeminiProvider, GroqProvider, LLMProvider
from .pipeline import QueryOptions, QueryResult, retrieve, run_query
from . import chatlog

load_dotenv()  # .env -> process env: server-side fallback for BYOK keys
log = logging.getLogger(__name__)

PROVIDERS: dict[str, type[LLMProvider]] = {
    "gemini": GeminiProvider,
    "groq": GroqProvider,
}
# Body api_keys > header > process env (.env fallback). Values are never
# logged anywhere in this module — only key *presence* is logged.
ENV_KEYS = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY",
            "typesafe": "TYPESAFE_API_KEY"}
# Pre-warm timing heuristic: a cached MarianMT load is ~1s, a Hub download
# is tens of seconds. Only used for the fetched-vs-cached log line.
_FETCH_THRESHOLD_S = 5.0


class ApiKeys(BaseModel):
    """Per-request BYOK keys (body). Empty/missing -> header -> .env."""

    gemini: str | None = None
    groq: str | None = None
    typesafe: str | None = None


class ChatRequest(BaseModel):
    """Request shape per ARCHITECTURE.md section 5 (all optional)."""

    query: str = ""
    system: str | None = "dnd-5e"  # "all" -> None (no filter), like the CLI
    k: int | None = Field(default=None, ge=1)
    provider: str = "gemini"
    books: str = "all"  # "all" -> None; otherwise comma-separated names
    jev: bool = False
    no_intent: bool = False
    content_only: bool = False
    api_keys: ApiKeys = Field(default_factory=ApiKeys)


def _utc_now() -> str:
    """Current UTC timestamp for envelope meta. Tiny + isolated."""
    return datetime.now(timezone.utc).isoformat()


def success_envelope(data: dict) -> dict:
    """REST success envelope (api-design: data + meta). Pure."""
    return {"data": data, "meta": {"timestamp": _utc_now()}}


def error_envelope(code: str, message: str) -> dict:
    """REST error envelope (api-design: error + meta). Pure."""
    return {"error": {"code": code, "message": message},
            "meta": {"timestamp": _utc_now()}}


def parse_books_arg(value: str) -> list[str] | None:
    """'all' -> None (no filter); otherwise stripped non-empty names. Pure."""
    if value.strip().lower() == "all":
        return None
    return [b.strip() for b in value.split(",") if b.strip()]


def build_query_options(body: ChatRequest) -> QueryOptions:
    """Map the web request onto pipeline flags (mirrors ask.py). Pure."""
    system = (None if (body.system or "").strip().lower() == "all"
              else body.system)
    return QueryOptions(
        k=body.k,
        system=system,
        sourcebooks=parse_books_arg(body.books or "all"),
        use_gate=body.jev,
        use_intent=not body.no_intent,
        content_only=body.content_only,
    )


def make_provider(name: str) -> LLMProvider:
    """Provider by name; ValueError on unknown (handler maps to 400). Pure."""
    cls = PROVIDERS.get((name or "").lower())
    if cls is None:
        raise ValueError(f"unknown provider '{name}' "
                         f"(expected one of {sorted(PROVIDERS)})")
    return cls()


def collect_keys(body_keys: ApiKeys, h_gemini: str | None,
                 h_groq: str | None, h_typesafe: str | None) -> dict[str, str]:
    """Resolve BYOK keys: body wins over header; '' = fall back to .env.

    Returns {ENV_NAME: value}; empty values mean "use process env".
    Pure (reads nothing, logs nothing — values must never reach logs).
    """
    by_name = {"gemini": (body_keys.gemini, h_gemini),
               "groq": (body_keys.groq, h_groq),
               "typesafe": (body_keys.typesafe, h_typesafe)}
    return {ENV_KEYS[k]: (explicit or header or "")
            for k, (explicit, header) in by_name.items()}


@contextmanager
def scoped_api_keys(keys: dict[str, str]) -> Iterator[None]:
    """Apply explicit BYOK keys as process env for one call, then restore.

    Providers read os.environ at complete() time and core is untouched, so
    per-request keys ride the env only for the duration of the call.
    Single-user local server: no lock (concurrent differing keys could race;
    acceptable for localhost MVP, never for multi-tenant hosting).
    """
    saved = {name: os.environ.get(name) for name in keys if keys[name]}
    try:
        for name, value in keys.items():
            if value:
                os.environ[name] = value
        yield
    finally:
        for name, old in saved.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


def sources_of(hits: list[dict]) -> list[dict]:
    """Compact source list for the answer payload. Pure."""
    out = []
    for h in hits:
        meta = h.get("metadata", {}) or {}
        out.append({"sourcebook": meta.get("sourcebook", "?"),
                    "page": meta.get("page", "?"),
                    "score": h.get("score")})
    return out


def gate_summary(gated: list[dict] | None) -> list[dict] | None:
    """Compact Jev gate records for the debug panel. Pure.

    The chunk text is already in "chunks"; repeating it per record would
    double the payload. None (gate off/failed) stays None.
    """
    if gated is None:
        return None
    out = []
    for rec in gated:
        hit = rec.get("hit", {}) or {}
        meta = hit.get("metadata", {}) or {}
        out.append({"id": hit.get("id"), "sourcebook": meta.get("sourcebook"),
                    "page": meta.get("page"), "route": rec.get("route"),
                    "answers": rec.get("answers", {})})
    return out


def answer_payload(query: str, result: QueryResult, provider: str,
                   latency_ms: int) -> dict:
    """Full answer object — the SAME shape for /chat and stream finale.

    The stream's done event and POST /chat return identical data, so the
    frontend renders one code path for both. Pure.
    """
    return {"query": query, "answer": result.answer,
            "sources": sources_of(result.hits), "chunks": result.hits,
            "intent": result.intent, "list_all": result.list_all,
            "k": result.k, "width": result.width, "provider": provider,
            "latency_ms": latency_ms,
            # Debug panel (KNOWN_ISSUES #9): None renders as '—'.
            "query_lang": result.query_lang,
            "intent_confidence": result.intent_confidence,
            "gated": gate_summary(result.gated)}


def stream_tokens(text: str, words_per: int = 12) -> list[str]:
    """Split an answer into word groups for SSE token events. Pure."""
    words = text.split()
    return [" ".join(words[i:i + words_per])
            for i in range(0, len(words), words_per)]


def _settings_of(body: ChatRequest) -> dict:
    """Request flags snapshot for the chat log (no keys inside). Pure."""
    return {"system": body.system, "books": body.books, "k": body.k,
            "provider": body.provider, "jev": body.jev,
            "no_intent": body.no_intent, "content_only": body.content_only}


def log_chat(body: ChatRequest, payload: dict, latency_ms: int,
             keys: dict[str, str]) -> None:
    """Append one JSONL chat-log line (query->chunks->answer->sources).

    Never raises (chatlog.append_entry is total); keys pass as presence
    flags only — values never reach the log. Errors are not logged: the
    schema requires an answer, which failures lack.
    """
    entry = chatlog.build_chat_entry(
        query=payload["query"], answer=payload["answer"],
        hits=payload["chunks"], sources=payload["sources"],
        intent=payload["intent"], list_all=payload["list_all"],
        k=payload["k"], width=payload["width"], provider=body.provider,
        latency_ms=latency_ms, settings=_settings_of(body),
        keys_present={name: bool(value) for name, value in keys.items()})
    chatlog.append_entry(entry)


def run_chat_sync(query: str, provider: LLMProvider, opts: QueryOptions,
                  keys: dict[str, str]) -> QueryResult:
    """Blocking pipeline call for the worker thread (sync CPU core ~200ms).

    Runs off the event loop via anyio.to_thread; BYOK keys scoped to the
    call. Answer errors propagate (handler -> error event/envelope); only
    intent/gate stages are fail-safe silenced inside the pipeline.
    """
    with scoped_api_keys(keys):
        return run_query(query, provider, opts)


def prewarm_translations_sync() -> dict:
    """Load LangMap + warm MarianMT packs. Sync (runs in a worker thread).

    Never raises: any failure degrades to raw-query retrieval, so boot must
    never fail because a translation model is missing. Returns a JSON-safe
    status dict stored on app.state.prewarm and surfaced via /health.
    """
    try:
        from .index import ensure_translation_packs
        from .retrieve import load_lang_map
    except Exception as exc:  # pragma: no cover — import-time only
        log.warning("pre-warm skipped (imports unavailable: %s)",
                    type(exc).__name__)
        return {"status": "skipped", "reason": "imports unavailable",
                "pairs": {}}
    try:
        lang_map = load_lang_map()
    except Exception as exc:
        log.warning("pre-warm skipped (LangMap unreadable: %s)",
                    type(exc).__name__)
        return {"status": "skipped", "reason": "LangMap unreadable",
                "pairs": {}}
    if not lang_map:
        log.info("pre-warm skipped: no book languages in manifest")
        return {"status": "skipped", "reason": "no book languages",
                "pairs": {}}
    details: dict[str, dict] = {}
    outcomes = ensure_translation_packs(
        lang_map, ensure_fn=lambda src, tgt: _timed_ensure(src, tgt, details))
    pairs = {f"{src}->{tgt}": ok for (src, tgt), ok in outcomes.items()}
    status = "ready" if pairs and all(pairs.values()) else "partial"
    # "pairs" keeps its {name: bool} shape (UI contract); "details" adds
    # per-pair seconds + fetched/cached so a slow first boot is explainable.
    return {"status": status, "pairs": pairs, "details": details,
            "languages": lang_map}


def _timed_ensure(src: str, tgt: str,
                  record: dict[str, dict] | None = None) -> bool:
    """Warm one translation pair, logging fetched-vs-cached. Never raises.

    Injectable ensure_fn for ensure_translation_packs: a cached MarianMT
    load is ~1s, a Hub download tens of seconds, so duration reveals
    whether the pair was fetched or already cached. record (optional)
    collects {"src->tgt": {ok, seconds, source}} for /health.
    """
    from .translate import translate as _translate

    started = time.perf_counter()
    try:
        ok = bool(_translate("test", src, tgt))
    except Exception as exc:
        log.warning("pre-warm %s->%s failed (%s); raw-query fallback",
                    src, tgt, type(exc).__name__)
        if record is not None:
            record[f"{src}->{tgt}"] = {"ok": False, "seconds": round(
                time.perf_counter() - started, 1), "source": "error"}
        return False
    elapsed = time.perf_counter() - started
    how = "fetched" if elapsed >= _FETCH_THRESHOLD_S else "cached"
    if record is not None:
        record[f"{src}->{tgt}"] = {"ok": ok, "seconds": round(elapsed, 1),
                                   "source": how}
    if ok:
        log.info("pre-warm %s->%s: ready (%.1fs, %s)", src, tgt, elapsed, how)
    else:
        log.warning("pre-warm %s->%s: missing (%.1fs); "
                    "retrieval falls back to raw query", src, tgt, elapsed)
    return ok


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup pre-warm (lifespan, not deprecated on_event).

    Translation packs warm BEFORE the first request so the first query never
    stalls mid-request on a fresh machine (ARCHITECTURE.md section 6). The
    sync warm runs off-loop; boot never fails on model errors.
    """
    app.state.prewarm = await anyio.to_thread.run_sync(
        prewarm_translations_sync)
    yield


templates = Jinja2Templates(directory="templates")
app = FastAPI(title="RAGOUT web")
app.state.prewarm = {"status": "not_started", "pairs": {}}
app.router.lifespan_context = lifespan
# CORS: same-origin UI needs nothing; no allowlist until a split
# frontend/backend deployment exists (security-patterns: least privilege).


@app.get("/")
def index(request: Request):
    """Serve the chat UI (templates/chat.html lands in subtask 6.2)."""
    # Starlette >=0.29 arg order: TemplateResponse(request, name, context).
    return templates.TemplateResponse(request, "chat.html")


@app.get("/health")
def health():
    """Liveness + readiness, incl. translation pre-warm status."""
    prewarm = getattr(app.state, "prewarm",
                      {"status": "unknown", "pairs": {}})
    return success_envelope({"status": "ok", "prewarm": prewarm})


def _preflight(body: ChatRequest) -> tuple[str, str] | None:
    """Shared validation for chat routes. None = proceed. Pure.

    Returns (code, message) so callers can render it as a JSON error
    envelope (POST /chat) or an SSE error event (POST /chat/stream —
    SSE keeps HTTP 200 once the stream contract starts).
    """
    if not body.query or not body.query.strip():
        return ("EMPTY_QUERY", "query must not be empty")
    try:
        make_provider(body.provider)
    except ValueError as exc:
        return ("UNKNOWN_PROVIDER", str(exc))
    return None


def _provider_and_opts(body: ChatRequest) -> tuple[LLMProvider, QueryOptions]:
    """Build provider + pipeline options for a request. Thin composition."""
    return make_provider(body.provider), build_query_options(body)


@app.post("/chat")
async def chat(body: ChatRequest,
               request: Request,
               x_gemini_api_key: str | None = Header(default=None),
               x_groq_api_key: str | None = Header(default=None),
               x_typesafe_api_key: str | None = Header(default=None)):
    """Non-streaming answer — same data shape as the stream finale."""
    problem = _preflight(body)
    if problem is not None:
        code, message = problem
        status = 400
        return JSONResponse(status_code=status,
                            content=error_envelope(code, message))
    keys = collect_keys(body.api_keys, x_gemini_api_key, x_groq_api_key,
                        x_typesafe_api_key)
    if any(keys.values()):
        log.info("BYOK: explicit keys for %s (values never logged)",
                 sorted(n for n, v in keys.items() if v))
    provider, opts = _provider_and_opts(body)
    started = time.perf_counter()
    try:
        # Sync CPU core (~200ms) off the event loop — never block it.
        result = await anyio.to_thread.run_sync(
            run_chat_sync, body.query, provider, opts, keys)
    except RuntimeError as exc:
        # Provider/upstream failure (bad key, model retired): user-safe msg.
        return JSONResponse(status_code=502,
                            content=error_envelope("PROVIDER_ERROR", str(exc)))
    except Exception:
        log.exception("chat failed (query length %d)", len(body.query))
        return JSONResponse(status_code=500,
                            content=error_envelope("INTERNAL_ERROR",
                                                   "generation failed"))
    latency_ms = int((time.perf_counter() - started) * 1000)
    payload = answer_payload(body.query, result, body.provider, latency_ms)
    log_chat(body, payload, latency_ms, keys)
    return success_envelope(payload)


@app.post("/search")
async def search_chunks(body: ChatRequest,
                        x_typesafe_api_key: str | None = Header(default=None)):
    """Retrieved chunks for the frontend 'Show chunks' expander."""
    if not body.query or not body.query.strip():
        return JSONResponse(status_code=400,
                            content=error_envelope("EMPTY_QUERY",
                                                   "query must not be empty"))
    keys = collect_keys(body.api_keys, None, None, x_typesafe_api_key)
    opts = build_query_options(body)
    try:
        # Retrieval is sync CPU work — off the event loop like /chat.
        res = await anyio.to_thread.run_sync(_retrieve_sync, body.query,
                                             opts, keys)
    except Exception:
        log.exception("search failed (query length %d)", len(body.query))
        return JSONResponse(status_code=500,
                            content=error_envelope("RETRIEVAL_ERROR",
                                                   "retrieval failed"))
    return success_envelope({"query": body.query, "chunks": res.hits,
                             "intent": res.intent, "k": res.k,
                             "width": res.width,
                             "query_lang": res.query_lang,
                             "intent_confidence": res.intent_confidence,
                             "gated": gate_summary(res.gated)})


def _retrieve_sync(query: str, opts: QueryOptions,
                   keys: dict[str, str]):
    """Blocking retrieve() for the worker thread (keys scope the Jev gate)."""
    with scoped_api_keys(keys):
        return retrieve(query, opts)


@app.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(body: ChatRequest, request: Request,
                      x_gemini_api_key: str | None = Header(default=None),
                      x_groq_api_key: str | None = Header(default=None),
                      x_typesafe_api_key: str | None = Header(default=None)):
    """SSE answer stream: token* -> done (same shape as POST /chat).

    FastAPI's SSE contract: this is an async *generator* yielding
    ServerSentEvent (response_class=EventSourceResponse is only the
    marker + content-type). The core pipeline is non-streaming, so tokens
    are word groups of the generated answer; the done event carries the
    full payload (answer + sources + chunks). Errors arrive as an error
    event (SSE keeps HTTP 200 once the stream contract starts).
    Disconnects stop the stream immediately.
    """
    problem = _preflight(body)
    if problem is not None:
        code, message = problem
        yield ServerSentEvent(event="error",
                              data={"code": code, "message": message})
        return
    keys = collect_keys(body.api_keys, x_gemini_api_key, x_groq_api_key,
                        x_typesafe_api_key)
    if any(keys.values()):
        log.info("BYOK (stream): explicit keys for %s (values never logged)",
                 sorted(n for n, v in keys.items() if v))
    provider, opts = _provider_and_opts(body)

    started = time.perf_counter()
    try:
        # Sync CPU core (~200ms) off the event loop — never block it.
        result = await anyio.to_thread.run_sync(
            run_chat_sync, body.query, provider, opts, keys)
    except RuntimeError as exc:
        yield ServerSentEvent(
            event="error",
            data={"code": "PROVIDER_ERROR", "message": str(exc)})
        return
    except Exception:
        log.exception("chat stream failed (query length %d)",
                      len(body.query))
        yield ServerSentEvent(
            event="error",
            data={"code": "INTERNAL_ERROR",
                  "message": "generation failed"})
        return
    latency_ms = int((time.perf_counter() - started) * 1000)
    # Answer is fully generated (non-streaming core); log before emitting
    # tokens so a disconnect still leaves the artifact.
    log_chat(body, answer_payload(body.query, result, body.provider,
                                 latency_ms), latency_ms, keys)
    async for event in _stream_answer(request, result, body.query,
                                      body.provider, latency_ms):
        yield event


async def _stream_answer(request: Request, result: QueryResult, query: str,
                         provider: str, latency_ms: int):
    """Yield token events then the done finale; stops on disconnect."""
    for piece in stream_tokens(result.answer):
        if await request.is_disconnected():
            return  # client gone — stop, never send done
        yield ServerSentEvent(event="token", data={"text": piece})
    if await request.is_disconnected():
        return
    yield ServerSentEvent(
        event="done",
        data=answer_payload(query, result, provider, latency_ms))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser (pure: no side effects, explicit construction)."""
    parser = argparse.ArgumentParser(
        prog="ragout.server",
        description="RAGOUT web server (FastAPI + htmx/Alpine.js chat UI).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    return parser


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Route ragout.* logs to stderr under uvicorn (KNOWN_ISSUES #10).

    uvicorn's default config only gives uvicorn.* loggers a handler, so the
    pre-warm progress lines went nowhere and a 40-60s first boot looked
    frozen. Idempotent: one handler, however often main() runs.
    """
    logger = logging.getLogger("ragout")
    logger.setLevel(level)
    if not any(getattr(h, "_ragout", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(levelname)s:     %(name)s %(message)s"))
        handler._ragout = True
        logger.addHandler(handler)
    return logger


def main(argv: list[str] | None = None) -> None:
    """Boot the web server via uvicorn (thin wrapper, explicit deps)."""
    args = build_parser().parse_args(argv)
    import uvicorn

    configure_logging()
    uvicorn.run("ragout.server:app", host=args.host, port=args.port)


if __name__ == "__main__":
    sys.exit(main())
