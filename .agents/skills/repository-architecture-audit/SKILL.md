---
name: repository-architecture-audit
description: Audit an existing repository before architecture or refactoring work. Use when asked to understand the codebase, plan backend/frontend changes, review architecture, or prepare an implementation roadmap.
---

# Repository Architecture Audit

## Objective
Understand the **actual existing implementation** before proposing a migration. Default to non-destructive read-only inspection.

## Steps
1. Inspect repository root, README, manifests, package locks, containers, deployment manifests, CI workflows, env templates (never print secret values).
2. Identify frontend framework, backend runtime, API contracts, persistence/ORM/migrations, auth/session, jobs, AI providers, object storage, billing and feature flags.
3. Trace **one real user journey** from UI route -> request -> server authorization -> service -> database -> response.
4. Map resource ownership across user, campaign, membership, character, document, job and media; identify DM-only data paths.
5. Assess testing, observability, backups, rollback, security controls and known bottlenecks.
6. Mark claims as **Observed** (file + line), **Inferred** (evidence), or **Unknown** (question/test). Do not assume FastAPI, React or PostgreSQL if not found.
7. Produce incremental recommendations and ADR candidates; flag duplicate existing features.

## Deliverables
- `docs/architecture/current-state.md` with architecture diagram and precise repository paths.
- `docs/architecture/gap-analysis.md` with capability, current implementation, risk, recommended change and priority.
- Top 10 risks sorted by impact and evidence, and a no-regrets first PR scope.

## Stop rules
Never overwrite configs, run production migrations, rotate keys, or rewrite modules during an audit. If code is absent, explicitly say the architecture cannot be verified.

## Example
"Audit this D&D SaaS repo and determine whether we can add image and RAG workers without rewriting the chat."
