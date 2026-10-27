---
name: devops-observability
description: Review or configure secure deployment, CI/CD, Docker, monitoring, backups and rollback for a FastAPI or equivalent SaaS. Use when deploying, adding environments, production readiness or incident runbooks.
---

# DevOps, Observability & Recovery

## Steps
1. Audit actual hosting, build pipeline, secrets, infra, DB, DNS, CDN, image storage and operational constraints.
2. Separate local/staging/prod data and secrets. Harden containers; no root when possible; no public DB/Redis.
3. Build reproducible lockfile-based images and immutable releases. Add health/readiness endpoints.
4. CI: lint/type/unit/integration/contract/security/FE build; deploy with migration preflight, smoke and rollback gates.
5. Structured logs, metrics/traces: p95/API errors, DB connections, queue lag, retries, AI spend, billing webhook failures, backup status.
6. Set target RPO/RTO and implement encrypted offsite DB backups and object-store recovery; test restoration regularly.
7. Write runbook: provider outage, stuck queue, spend spike, failed migration, leaked key, restore, release rollback.
8. Add dashboards and alert routing without private prompt/document contents in telemetry.

## Scale posture
Start with simplest operable architecture (often Docker Compose on a VPS + managed/object storage). Split API from workers and DB when measurements justify it. Do not claim Kubernetes or multiple VPS are mandatory at 5,000 DAU.

## Stop rule
Never run destructive production actions, expose env contents, or overwrite user infrastructure without explicit approval and backup plan.

## Example
"Prepare our existing FastAPI app for paid users, with backups and incident response."
