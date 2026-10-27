---
name: architecture-decision
description: Write and review architecture decisions for an existing SaaS codebase. Use for proposed refactors, choosing modules vs microservices, database/queue tradeoffs, and avoiding unnecessary rewrites.
---

# Architecture Decision (ADR)

## Workflow
1. Load `docs/architecture/current-state.md` if present and confirm actual technology and constraints from code.
2. Define the business scenario, affected user journey, scale assumptions and failure modes.
3. Present **at least two viable alternatives** (including keep-existing when appropriate) with pros, cons, migration cost and reversibility.
4. Review tenant isolation, data consistency, deployment, operational complexity, AI cost, testability and backwards compatibility.
5. Recommend the smallest safe change that achieves the requirement; use modular monolith with independently scaled workers unless measurements justify splitting services.
6. Write an ADR with Status / Context / Decision / Options / Tradeoffs / Rollout / Rollback / Tests / Trigger to revisit.
7. Define observability evidence needed to validate the choice.

## Rules
- DAU alone does not determine server count; gather peak concurrency, request mix, RPS, token/min and provider limits.
- Avoid Kubernetes, event buses, CQRS and independent vector stores absent demonstrated need.
- Do not convert hypothesized benchmarks into guaranteed SLOs.

## Example
"Should we migrate our FastAPI monolith to microservices before reaching 5,000 DAU?"
