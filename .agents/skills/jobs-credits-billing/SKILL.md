---
name: jobs-credits-billing
description: Implement asynchronous image/audio/PDF jobs and correct paid usage accounting. Use for Celery or existing queues, credit reservations, webhook handling, retries, idempotency, and refunds.
---

# Async Jobs, Credits & Billing

## Workflow
1. Identify existing queue/broker, payment provider, credit ledger and provider status callbacks.
2. Define job states `QUEUED, RUNNING, SUCCEEDED, FAILED, CANCELLED`, timeouts, queue names, retries with jitter, dead-letter handling.
3. Validate user entitlement and price estimate; **atomically reserve** quota/budget keyed by unique idempotency token.
4. Enqueue after committed reservation (transactional outbox if needed); worker uses a dedupe guard for replays/restarts.
5. On confirmed success post usage capture; on failure release reservation/refund as policy. Store immutable audit entries.
6. Reject forged, replayed, stale and out-of-order payment webhooks; verify signatures **server-side** and dedupe event IDs.
7. Provide poll/SSE result endpoint and safe status, no leaking provider raw errors.
8. Test 100 concurrent duplicate submits, worker crash at each state, timeout, provider partial success and cancellation race.

## Invariants
One billable logical action -> at most one committed debit. Redis counters aren't a financial ledger. Frontend checkout redirect is not proof of payment. Cache or queue retries never bypass quotas.

## Example
"Add credits for token image generation and ensure a worker retry never double-charges."
