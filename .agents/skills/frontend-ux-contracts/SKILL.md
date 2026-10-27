---
name: frontend-ux-contracts
description: Build or review frontend flows against typed backend contracts for D&D campaign, character, rules, and media UI. Use for React/Next.js or current frontend feature development and UX resilience.
---

# Frontend UX and Contracts

## Preflight
Discover the actual framework, router, UI library, forms, query caching, typed API generation and existing features. Follow their conventions; no framework migration by default.

## Checklist
1. Map user, permission and feature-entitlement requirements; identify server API contracts.
2. Model states: idle, validating, streaming, queued, success, error, cancelled, quota exhausted, forbidden, stale, offline.
3. Implement accessible keyboard/focus management and responsive layouts; semantic controls and meaningful errors.
4. Use typed client methods from OpenAPI if available. Avoid silent casts of server data or duplicating data schemas.
5. SSE for one-way LLM streaming and jobs when suitable; WebSockets only for actual bidirectional coordination.
6. Never place AI provider keys, payment secrets or private campaign material into public JavaScript or telemetry.
7. Authorize **again on server**. UI hiding does not equal access control.
8. Add component tests and E2E for role separation, slow networks, retries and streaming disconnects.

## Product-specific patterns
- Cite rules documents with page/section, indicate edition and homebrew overrides.
- For media: display estimated credit cost before start, eventual job state and downloadable artifact.
- For Co-DM: distinguish `Draft` vs `Canon` and clearly label private DM notes.
- For mechanics: display server-computed numbers; frontend calculations are preview-only.

## Example
"Create the image-generation view with credits, queued state and saved history."
