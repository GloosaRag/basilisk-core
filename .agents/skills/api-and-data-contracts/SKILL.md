---
name: api-and-data-contracts
description: Review API schemas, database migrations, data models, and compatibility between frontend and backend. Use when adding endpoints, evolving PostgreSQL schema, designing DTOs, or handling API versioning.
---

# API and Data Contracts

## Procedure
1. Read current OpenAPI, DTOs, ORM models, migrations and frontend API bindings.
2. Specify ownership (`user_id`, `campaign_id`), visibility, lifecycle, indexes, constraints, retention and revision/version semantics.
3. Define contract with positive/negative cases, errors, nullable fields, pagination, idempotency and dates/time zones.
4. Prefer backward-compatible additive schema migrations: expand -> deploy compatible code -> backfill -> contract.
5. Keep document text/embeddings/asset binaries separate from transactional metadata where applicable.
6. Specify transactional boundaries, unique keys and `SELECT ... FOR UPDATE`/optimistic versioning when correctness needs it.
7. Provide DB queries, OpenAPI diff, typed client regen and integration tests.

## Mandatory test cases
Cross-tenant IDOR/BOLA; list endpoint filters; field-level DM visibility; double-submit/concurrent update; historical document version; deleted/archived resources; old-client compatibility; failed migration recovery.

## Do not
- Add a new database or ORM just because the skill example uses it.
- Persist a monetary or credit balance without an auditable ledger.
- Apply RLS without checking connection pool/session context safety.

## Example
"Add document_chunks with pgvector and secure retrieval by campaign membership."
