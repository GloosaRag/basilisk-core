# Current state — Basilisk (core + server + client)

Repository audit for the TTRPG specs (`docs/TZ_TTRPG_Core_Architecture_RU.md`
§0.3; TZ_AI_TTRPG_Expansion v1.1 §19 "Phase 0"). Scope: D&D only.
Audited 2026-10-27 at core `9260762`, server `300a52b`, client `1bb2c8b`
(all `development`). Read-only; nothing was changed to produce it.
Evidence re-bound to commits for Master ТЗ v2.0 task P00.M01.S01.T01 (§0).

Evidence tags: **Observed** = seen in code (path:line; core paths are
relative to this repo, `server/` = GloosaRag/basilisk-server, `client/` =
GloosaRag/basilisk-client), **Inferred** = follows from evidence,
**Unknown** = not verifiable from the repositories.

## 0. Evidence baseline (P00.M01.S01.T01, 2026-10-27)

Reported = stated in a status message without an attached artifact.
Verified = a command run or CI run recorded below (re-run on these exact
commits). GitHub renamed the repositories to `GloosaRag/basilisk-core`,
`basilisk-server`, `basilisk-client`. At these baseline commits the local
remotes and the server's core pin still used the redirected `glossa-*`
names; the `chore/rename-to-basilisk` change moves both to `basilisk-*`.

| Repo (branch) | Commit | Version tags | Local run (UTC) | Result | CI on that commit |
|---|---|---|---|---|---|
| core (`development`) | `8b6099c7e6f1` | `v0.3.0`, `v0.4.0`, `v0.5.0`, `v0.5.1` (latest); work since v0.5.1 **unreleased** | 2026-10-27 18:05 `uv run python -m unittest discover -s tests` · `uv run python evals/run.py --quiet --scope scoped` / `--scope all` (SRD 5.1 index, hash-checked PDF) | **Verified:** 612 tests OK · evals PASS 24 / FAIL 15 / SKIP 2, SAME 37 BETTER 2 **REGRESSION 0** (both scopes) | CI success (test, lint, typecheck, secrets): actions/runs/40547486344; Eval success on `024521a9`: actions/runs/40543962297 (Eval is not run per docs-only commit) |
| server (`development`) | `300a52b48dfb` | **none** (no git tags; releases were branches `release/prod-v0.x`) | 2026-10-27 18:05 `uv run pytest` (PostgreSQL 16 + Redis 7 from `docker compose`, real core `024521a` installed) | **Verified:** 179 passed, 0 skipped, coverage 97.77% (gate 90%) | CI success, all 7 jobs (lint, typecheck, test, test-core, audit, secrets, docker): actions/runs/40546787184 |
| client (`development`) | `1bb2c8b95b8f` | **none** | **Not run locally** (machine has Node 22; the client pins Node 24) | **Reported** by CHANGELOG; CI verified only what CI covers | CI success, 10 jobs incl. e2e (fake server) and contract (vendored copy): actions/runs/40215002354 — the vendored contract predates the server's notebook/auth/source APIs and still contains `/v1/feedback` (known defect) |

CI links are relative to `https://github.com/GloosaRag/basilisk-<repo>/`.
Not provided: CI logs for the 612/179 figures reported earlier in the day
(superseded by the runs above); any frontend run outside CI; release tags
for server and client.

## 1. Shape of the system

```text
client (React SPA)          server (FastAPI, one image, two processes)            core (Python library)
┌─────────────────┐  /api   ┌───────────────────────────────┐ in-process  ┌────────────────────────────┐
│ / chat (library)│──REST──▶│ api: auth, notebooks, sources,│──RagCore───▶│ RagEngine facade (api.py)  │
│ SSE ask stream  │◀──SSE───│ chat, notes, keys, studio     │   port      │ ingest → index builds      │
└─────────────────┘         │ worker (arq): ingest jobs     │────────────▶│ retrieve (hybrid + fan-out)│
                            └──┬──────────┬─────────┬───────┘             │ gate → answer → citations  │
                               │          │         │                     └──────────┬─────────────────┘
                          PostgreSQL    Redis    local volume                         │
                          (app data)   (queue)   blobs/ + core data/ (index builds)   Gemini / Groq (BYOK)
```

- **Observed:** three repositories, order core → server → client
  (`server/AGENTS.md` §0). The server is the only consumer of the core and
  imports it in one file (`server/src/basilisk_server/adapters/basilisk_core.py`).
- **Observed:** API and worker are separate processes of one image
  (`server/docker-compose.yml` services `api`, `worker`, `migrate`;
  `server/src/basilisk_server/worker.py:79`). Matches TZ ADR-001/002.
- **Observed:** no microservices, no event bus, no Kubernetes.

## 2. Stack inventory

| Area | What exists | Evidence |
|---|---|---|
| Core runtime | Python 3.11, uv, unittest; PyMuPDF < 2, multilingual-e5-small, MarianMT, rank-bm25 | `pyproject.toml`, `uv.lock` |
| Backend | FastAPI, Pydantic 2, SQLAlchemy 2 async + asyncpg, Alembic, arq + Redis, argon2, PyJWT, cryptography | `server/pyproject.toml` |
| Frontend | React 19, Vite, TanStack Router/Query, openapi-fetch, Zod, FSD + steiger, Vitest, Playwright | `client/package.json` |
| Database | PostgreSQL 16, 10 tables, 7 migrations (0001–0007) | `server/src/basilisk_server/db/models.py`, `server/migrations/versions/` |
| Vectors | **Not pgvector.** File-based index builds (numpy vectors + JSONL rows), exact cosine in RAM per process | `src/basilisk/store.py:106`, `:207`; ADR-0004 |
| Queue | Redis + arq, one ingest at a time per worker | `server/src/basilisk_server/worker.py:87`, `adapters/arq_queue.py:13` |
| Object storage | Local directory behind a `BlobStore` port (no S3) | `server/src/basilisk_server/adapters/file_blobs.py:18` |
| AI providers | Gemini, Groq; Typesafe "Jev" judge (optional) | `src/basilisk/llm.py:217`, `:286`, `:348` |
| Auth | e-mail + password, JWT access 15 min, rotating refresh cookie | `server/src/basilisk_server/api/auth.py:156-293`, `server/src/basilisk_server/auth.py` |
| Billing / payments | **None** | — |
| Feature flags | **None** (settings only) | `server/src/basilisk_server/config.py` |
| CI | core: ci, eval, promotion; server: ci (lint, mypy, pytest on Postgres+Redis, real-core tests, docker+Trivy, gitleaks, pip-audit), release-image | `.github/workflows/`, `server/.github/workflows/` |
| Deploy | Images to GHCR on tag; **no deploy job, no staging** | `server/.github/workflows/release-image.yml` |

## 3. Modules and their paths

**Core** (`src/basilisk/`): `api.py` facade — `search` :819, `ask` :915,
`ask_stream` :846, `brief` :690, `ingest` :755, `list_documents` :811,
`delete_document` :798, `list_domains` :556, `warmup` :577 · `store.py`
index builds, notebook-scoped masks :133 · `index.py` `add_document` :531,
`remove_document` :602, writer lock :414 · `ingest.py` `ingest_document`
:706 (PDF by magic bytes :686) · `retrieve.py` hybrid + translation
fan-out · `pipeline.py` · `llm.py` grounded prompt rules :32 ·
`citations.py` marker resolution :69, forgery neutralization :43 ·
`followup.py` follow-up rewrite :78 · `studio.py` briefing passages :38 ·
`domain/` + `adapters/dnd5e.py` (only adapter, `LOOSE` grounding :57).

**Server** (`server/src/basilisk_server/`): `api/v1.py` public library
search/ask/stream (no auth) · `api/auth.py` accounts · `api/notebooks.py`
CRUD + notebook search/ask/stream · `api/sources.py` uploads + jobs ·
`api/conversations.py` kept turns + history · `api/notes.py` ·
`api/keys.py` saved provider keys (AES-GCM, `secrets_box.py:41`) ·
`api/artifacts.py` Studio briefing · `services/ingest_job.py:53` worker
logic · `limits.py` body cap :30 and in-memory rate limiter :104 ·
`observability.py` JSON logs :77 + request id :45.

**Client** (`client/src/`): one route `/` (`app/router.tsx:5`), library
chat over `/v1/ask/stream` (`shared/api/ask-stream.ts:162`), domains,
health, settings, feedback.

## 4. One real journey traced

The only journey a user can do in the UI today — **library question with
streaming** (Observed):

1. `client/src/shared/api/ask-stream.ts:162` → `POST /api/v1/ask/stream`
   with BYOK headers (`:53`); keys kept in memory only
   (`client/src/features/settings/model/settings-store.ts:66`).
2. `server/src/basilisk_server/api/v1.py:232` → rate limit per client IP
   (in-memory) → `library_only` (`v1.py:172`, refuses a `notebook` id) →
   domain settings JSON-schema check → `BasiliskCore.ask_stream`.
3. **No authentication and no database** on this path — anonymous by design
   (BYOK pays the provider).
4. Core `api.py:846` → `pipeline.retrieve` (intent, language, translation
   fan-out, hybrid search over the shared library rows, optional Jev gate)
   → `llm.answer_stream` → `citation` events → `done`.

The notebook journey (register → notebook → upload → worker → ask in a
conversation) exists in the **API only** (Observed: routes above; live
smoke 2026-10-27 passed) — no UI for it yet (client paused for a new
design).

## 5. Ownership and visibility map

| Resource | Owner path | Evidence |
|---|---|---|
| users | — | `models.py:39` |
| notebooks | `owner_id` → user (single owner) | `models.py:66` |
| sources | notebook | `models.py:79`; checked via `owned_notebook` `api/notebooks.py:137` |
| jobs | `owner_id` + source | `models.py:105`; `GET /v1/jobs/{id}` filters owner `api/sources.py:305` |
| conversations / messages | notebook (+ owner) / conversation | `models.py:132`, `:149` |
| notes, artifacts | notebook | `models.py:178`, `:213` |
| api_credentials | user | `models.py:197` |
| index rows (core) | `notebook` metadata; none = public library | `src/basilisk/store.py:133` |

- **Observed:** every notebook route resolves the notebook through its
  owner and answers 404 for others (`api/notebooks.py:137`); tests cover
  cross-user access (`server/tests/test_notebooks.py`,
  `test_sources.py`, `test_notes.py`, `test_keys.py`).
- **Observed:** two fences for retrieval — server passes only this
  notebook's ready source ids (`api/notebooks.py:281`), core filters by
  notebook before ranking (`store.py:133`).
- **Observed: no campaigns, memberships, roles (DM/player/viewer),
  characters, sessions or DM-only fields.** A notebook is the only
  container and has exactly one user.

## 6. Quality, operations, security

- **Tests (Observed, run 2026-10-27):** core 612 unittest OK; server 179
  pytest OK, coverage 97.8% (gate 90%), on real PostgreSQL + Redis;
  retrieval evals SRD 5.1 0 REGRESSION (PASS 24/39). Client: 19 test files
  + Playwright against a fake server — **not run in this audit**.
- **Observability:** JSON logs with request id (Observed). **No metrics,
  tracing, alerting, AI spend accounting** (Observed: no
  prometheus/opentelemetry/langfuse/sentry in `server/`). Provider token
  usage is reported per answer in diagnostics only.
- **Backups / restore / runbooks / staging:** none in the repositories
  (Observed absence); hosting is **Unknown**.
- **Rollback:** immutable GHCR images per tag; Alembic downgrades exist and
  are tested (`server/tests/test_db.py`). No deploy pipeline (Observed).
- **Security controls (Observed):** argon2id, refresh rotation with reuse
  detection, saved keys AES-256-GCM bound to user+provider, security
  headers/CSP, trusted hosts, 64 KiB body cap (100 MB for uploads),
  gitleaks, pip-audit, Trivy, OpenAPI drift test. Prompt injection:
  CONTEXT declared untrusted (`llm.py:32`), passage headers neutralized
  (`citations.py:43`), citations validated against passages carried.
- **Upload handling (Observed):** PDF magic bytes, size cap, scanned-PDF
  refusal, parsing in the worker process. **No page cap, no AV, no sandbox
  or resource limits for the parser** (same image/network as the API).
- **Rate limits (Observed):** in-memory per process and per IP
  (`limits.py:104`) — not shared across replicas, no per-user quotas.

## 7. Known bottlenecks (Inferred)

- Every API and worker process holds the whole index build in RAM; every
  add/remove writes a full new build (`store.py:207`, `index.py:531`).
  Fine for an MVP corpus (SRD = 2,643 chunks); grows with every upload.
- Index and blobs live on a local volume shared by api and worker →
  single-host deployment only.
- Ingest is one job at a time per worker (`worker.py:87`).

## 8. Open questions (Unknown)

Where production will be hosted; expected DAU and concurrency; whether
platform-paid AI (not BYOK) is wanted at launch; which payment provider;
whether SRD 5.2.1 (2024) is in scope for the first release; licensing of
any non-SRD books users may upload (private only today).
