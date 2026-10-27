# Gap analysis — Basilisk vs the TTRPG specs (D&D only)

Against `docs/TZ_TTRPG_Core_Architecture_RU.md` (CA) and
TZ_AI_TTRPG_Expansion v1.1 (EX). Evidence: `current-state.md` (same date,
same commits). Status: **Have** / **Change** (exists, needs work) /
**Missing**. Priority follows EX §19.2 (P0 isolation, data validation,
Rules Engine, credits; P1 Rules QA, Co-DM memory, exports, recap/prep;
P2 images/TTS; P3 ambient, Roll20). Second domains (law, medicine) and
answer ratings are out of scope by product decision.

## 0. Evidence and the v2.0 plan

Statuses below were written against the commits and runs in
`current-state.md` §0 (core `8b6099c7e6f1`, server `300a52b48dfb`, client
`1bb2c8b95b8f`). Core and server rows are **verified** by local runs and
CI; client rows are **reported** (CI only). Master ТЗ v2.0
(`~/Desktop/ТЗ/Basilisk_Master_TZ_v2_0_RU.md`) is now the work plan: its
task IDs replace the priorities and ADR candidates below, and DEC-09
overrides ADR candidate 0008 — Notebook is **not** renamed to Campaign;
Workspace becomes the tenant boundary (P01.M02) and Campaign a separate
entity (P05). The Rules Engine belongs to the server (v2.0 §2.1, P05.M02),
not to the core as §5 below proposed.

## 1. Capability table

| # | Capability (spec) | Status | Current implementation | Risk if left | Recommended change | Prio |
|---|---|---|---|---|---|---|
| 1 | Repository audit (CA §0.3) | Have | this document + `current-state.md` | — | keep current with each phase | — |
| 2 | Modular monolith, API + workers (CA ADR-001/002) | Have | `server/` api + arq worker, one image | — | keep | — |
| 3 | Campaigns, memberships, roles DM/player/viewer (CA §2.4–2.5) | Missing | single-owner `notebooks` (`models.py:66`) | every new feature built on single-owner notebooks needs rework | ADR-0008: notebook → campaign with memberships; owner becomes DM | P0 |
| 4 | DM-only visibility filtered on server (CA §2.4, ACC-01) | Missing | no visibility fields | DM secrets leak once players exist | `visibility` on facts/notes/artifacts + separate player DTOs | P0 (with #3) |
| 5 | Rules Engine: dice, modifiers, proficiency, saves, slots, ruleset 2014/2024 (EX §8, CA §2.6) | Missing | none; rules only as LLM text | wrong numbers presented as rules | pure deterministic library + golden tests first (no-regrets PR) | P0 |
| 6 | Ruleset/edition on sources and chunks (EX §5, D3.2) | Missing | `adapters/dnd5e.py:58` says chunks carry no edition; only SRD 5.1 indexed | 2014 and 2024 rules mixed silently once 5.2.1 arrives | `edition` chunk metadata + filter; ingest SRD 5.2.1 (CC-BY) | P1 |
| 7 | Rules QA verdict contract (ALLOWED/FORBIDDEN/CONDITIONAL/UNKNOWN, source_refs from retrieval) (EX §5.3) | Change | grounded answer + validated citations (`citations.py:69`) | no machine-readable verdict | structured output schema validated server-side; citations already resolved from retrieval | P1 |
| 8 | Homebrew overrides with priority and conflicts (EX §5.4) | Missing | — | — | `rule_overrides` per campaign after #3 | P1 |
| 9 | Co-DM modes with typed blocks; campaign memory DRAFT/CANON (EX §4) | Missing | conversations, notes, briefing exist as building blocks | — | facts table with status/visibility; generation validated against a schema | P1 |
| 10 | Sessions, recap, prep pack, opt-in reminders (EX §9) | Missing | briefing (`api.py:690`) is the nearest building block | weak retention loop | sessions + summary/prep artifacts reusing the briefing path | P1 |
| 11 | Characters, versions, PDF/Foundry export, token (EX §3) | Missing | — | — | after Rules Engine (#5) | P1 |
| 12 | Image / TTS / ambient studio (EX §6–7) | Missing | — | — | after ledger (#14) | P2/P3 |
| 13 | AI gateway: model/version, prompt version, tokens, latency, cost, budgets (CA §6.1, EX §11.4) | Change | prompt version + token usage in diagnostics only; BYOK | no cost control once platform keys exist | persist an AI call record per request; budgets later | P1 |
| 14 | Usage ledger, quotas, credits (reserve/settle/release), tariffs (CA §7.2, EX §12) | Missing | none | unbounded cost; no tiers | ADR-0009: Postgres ledger + Redis counters; idempotency keys | P0 before any platform-paid AI |
| 15 | Billing + verified webhooks (CA §7.3) | Missing | — | — | after #14; provider **Unknown** | P1 |
| 16 | Rate limits shared across replicas, per user (CA §2.3) | Change | in-memory per IP per process (`limits.py:104`) | limits void with >1 replica | Redis-backed limiter keyed by user and IP | P1 |
| 17 | Idempotency-Key on billable/mutating POSTs (CA §4) | Missing | upload dedup by sha256 only | duplicate side effects on retry | middleware + unique key table, start with uploads and future billable calls | P1 |
| 18 | Error envelope with `request_id`, `retryable` (CA §4, EX §14.1) | Change | envelope `{error{code,message,details},meta{request_id}}` | client mapping differs from spec | add `retryable`; keep `meta.request_id` (additive) | P2 |
| 19 | Private-by-default RAG, scope before retrieval (CA ADR-008, ACC-02) | Have | notebook filter in core store (`store.py:133`) + server scope (`api/notebooks.py:281`), tests | — | extend scope from notebook to campaign with #3 | — |
| 20 | Vector store (CA ADR-003 pgvector) | Change | file builds, exact cosine in RAM, full rewrite per write (`store.py:207`, `index.py:531`) | memory/latency growth with uploads; single host | ADR-0010 with a measured trigger (chunks, p95, RAM); exact-vs-served check before any ANN | P2 |
| 21 | Object storage S3-compatible + signed URLs (CA ADR-005, §5.3) | Change | local `FileBlobStore` behind a port | single host; no downloads | S3/MinIO adapter on the same port; signed URLs when downloads are added | P1 |
| 22 | Upload security: allowlist, page cap, sandboxed parser, AV (CA §5.3, skill file-ingestion-security) | Change | magic bytes, size cap, scanned refusal, worker process | parser exploit or resource exhaustion from untrusted PDFs | page cap + per-job resource limits + parser timeout now; AV later | P1 |
| 23 | Formats TXT/MD/DOCX (EX §5.2) | Missing | PDF only | — | core parsers behind `ingest_document` | P1 |
| 24 | Account lifecycle: e-mail verification, password reset, deletion/export (CA §8, GDPR) | Missing | register/login/refresh/logout/me only | support burden; GDPR | add reset + delete-account (cascade + index purge) | P1 |
| 25 | Platform admin role + audit events (CA §2.4, §8.2) | Missing | — | no safe operations | `audit_events` table; admin role | P2 |
| 26 | Observability: metrics, traces, alerts, AI spend (CA §9.3) | Change | JSON logs + request id | blind production | Prometheus metrics + OpenTelemetry traces; spend from #13 | P1 |
| 27 | Backups, restore drill, staging, deploy, runbooks (CA §5.4, §9) | Missing | images only | data loss; no safe rollout | staging compose + nightly pg_dump + restore test + deploy job | P1 before real users |
| 28 | Load tests 1k/2k/5k DAU (CA §10) | Missing | — | capacity unknown | k6/Locust profiles with mocked providers (skill load-and-cost-modeling) | P2 |
| 29 | Frontend: campaign workspace, rules notebook, studio, typed contract (CA §3) | Change | library chat only; vendored contract has 7 paths and still calls removed `/v1/feedback` (`client/src/features/feedback/model/send-feedback.ts:21`) | current UI partly broken against today's server | rebuild on the new design; regenerate types from `server/openapi/openapi.json` | blocked on design |
| 30 | Product analytics, landing, onboarding, experiments (EX §10, §16) | Missing | — | — | frontend phase | P3 |
| 31 | Core releases (semver tags) | Change | server pins a `development` commit of the core | unreviewed core reaches the server | cut v0.6.0 (release branch → PR → tag) before a public release | P1 |

## 2. Duplicates to avoid

- Spec "documents / document_chunks" = our **sources** + core index rows;
  "generation_jobs" = our **jobs**; "artifacts" = our **artifacts**. Extend
  these, do not add parallel tables.
- Prep pack / session summary should reuse the briefing path
  (`RagEngine.brief`) instead of a new generation pipeline.
- Notebook search/ask and conversation ask already share `core_request`
  (`server/src/basilisk_server/api/notebooks.py`); campaign scope must plug
  into that one function, not fork it.

## 3. Top 10 risks (impact × evidence)

1. **No campaign/role model** (Observed `models.py:66`): DM/player
   separation — the spec's central access rule — does not exist; features
   built now on single-owner notebooks will need migration.
2. **No Rules Engine** (Observed absence): any mechanic is LLM text; the
   specs make deterministic rules P0 and a release gate (EX §18.3).
3. **No usage ledger or per-user quotas** (Observed `limits.py:104`):
   acceptable only while every AI call is BYOK; blocks tariffs and
   platform keys.
4. **Client contract drift** (Observed): the client calls a removed
   endpoint and knows none of the notebook/auth/source APIs.
5. **No backups, staging or deploy pipeline** (Observed absence): user
   data and uploads have no recovery path.
6. **Untrusted PDFs parsed without page cap or sandbox** (Observed
   `src/basilisk/ingest.py` loops over all pages): resource exhaustion or
   parser exploit in the worker.
7. **Index in RAM per process, full rewrite per upload** (Observed
   `store.py:207`): fine now, degrades with uploads; no trigger defined.
8. **Single-host storage** (Observed `file_blobs.py:18`, shared index
   volume): blocks horizontal scaling and safe downloads.
9. **No metrics, traces or alerts** (Observed absence): incidents and AI
   cost spikes would be invisible.
10. **Core consumed from an unreleased commit** (Observed
    `server/pyproject.toml`): no reviewed release boundary between core
    and server.

## 4. ADR candidates

- **ADR-0008 Notebook → Campaign**: memberships (owner = DM, player,
  viewer), invitations, DM-only visibility, campaign scope for retrieval;
  migration that keeps today's notebooks as campaigns. Decision needed
  before Co-DM, sessions, homebrew.
- **ADR-0009 Usage ledger and quotas**: Postgres ledger (reserve / settle /
  release with idempotency keys), Redis counters for rate limits, tiers as
  configuration.
- **ADR-0010 Rules Engine placement**: pure deterministic library in the
  core (no I/O, injected RNG) + server commands with audit and state
  revisions.
- **ADR-0011 Vector storage trigger**: keep exact file builds until a
  measured limit (chunks, RAM, p95), then pgvector with the exact-vs-served
  check.
- **ADR-0012 Editions**: SRD 5.1 / 5.2.1 as separate sources with an
  `edition` tag and an explicit per-campaign ruleset.

## 5. No-regrets first PR

**Rules Engine foundation in the core** — independent of the campaign
decision, P0 in both specs, no data model or API change required:

- `basilisk/rules/` (or a sibling package): ruleset ids `5e-2014` /
  `5e-2024`; ability modifier, proficiency bonus by level, dice notation
  parser (`NdM±K`, bounded), advantage/disadvantage, roll records with
  formula and components; RNG injected (CSPRNG by default).
- Unsupported mechanics return `UNSUPPORTED_RULE`, never a guess.
- Golden tests from EX §8.6 (score 8 → −1, 10 → 0, 18 → +4; bounds;
  ruleset mismatch refused).
- Exposed later through the server as commands with idempotency and
  audit, once ADR-0008/0010 are accepted.
