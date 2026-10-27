---
name: fastapi-core-backend
description: Implement or review modular Python FastAPI backend services in the existing TTRPG application. Use for API endpoints, service layers, Pydantic DTOs, SQLAlchemy transactions, and integration changes.
---

# Core Backend Engineering

## Before editing
Read the existing routers, dependency injection, models, migrations, tests and conventions. If this repo is not FastAPI, adapt principles instead of introducing a second backend stack.

## Implementation loop
1. Define capability and owner module: identity/campaign/character/session/rules/documents/retrieval/AI/media/billing/usage.
2. Define request/response DTO, stable error codes, authorization policy, transaction boundaries and idempotency requirements.
3. Implement minimal domain/service logic, thin transport/router and injectable provider adapters; avoid circular imports.
4. Validate inputs and server-owned IDs; use async for I/O, never block event loop with OCR, CPU-heavy parsing or sync HTTP.
5. Place long work on job workers; bound provider timeouts, retry and concurrency.
6. Create additive DB migrations, rollback/roll-forward strategy and permission, validation, concurrency tests.
7. Regenerate OpenAPI/types if current project supports it; run format/lint/type/tests.

## TTRPG invariants
- `campaign_id` ownership checked in a shared access policy and at the resource query boundary.
- DM-only content never serialized to player DTO.
- AI cannot mutate paid usage or character statistics without validated domain commands.
- Ruleset `2014/2024` explicitly present in mechanical computations.
- Errors return safe codes; do not leak traces or cross-tenant resource existence.

## Output
Changed files, new/modified endpoints, schema/migrations, tests executed, outstanding risks.

## Example
"Add an authenticated API to confirm a generated NPC as canon in a campaign."
