---
name: test-and-release-gate
description: Create test coverage and release checks for architecture changes in TTRPG SaaS. Use for PR acceptance, regressions, feature flag rollout, permission tests, worker recovery and quality gates.
---

# Test and Release Gate

## Test pyramid
1. Unit: pure rules math, schema validation, deterministic state transitions, cache key builders.
2. Integration: DB migrations, document ACL, provider adapters with fakes, credit reservation/concurrency, idempotency.
3. Contract: OpenAPI compatibility and frontend generated type alignment.
4. End-to-end: DM canon approval, player view denial, upload -> RAG citation, character export, media job retry, plan limit.
5. Security: IDOR/BOLA, DM-only fields, malicious PDF prompt, webhook replay, signed URL expiry.
6. Recovery/load: worker crash states, backup restore, 1%/5% concurrency profiles, rollout/rollback.

## Steps
- Inspect current test tooling; do not replace frameworks without reason.
- Tie tests to changed behavior and risk. Add negative tests for every new privileged endpoint.
- Run available commands and report actual outcome. Never state tests passed without output.
- Document skipped tests, mock vs real provider coverage, migration/rollback safety.
- Fail release for confirmed cross-tenant leaks, double debits, no recoverable backup or broken critical flows.

## Final PR report
Scope; modified paths; tests and exact commands; results; open risks; migration actions; monitoring/rollback plan; human-approval needs.

## Example
"Verify a PR adding async image generation and Premium monthly credit limits."
