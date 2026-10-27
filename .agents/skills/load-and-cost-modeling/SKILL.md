---
name: load-and-cost-modeling
description: Plan and test load and AI unit economics for 1k/2k/5k daily active users. Use when estimating capacity, autoscaling, token costs, cache hit ratio and SaaS margin.
---

# Performance & Unit Economics

## Model inputs (require measurement)
DAU, peak concurrency percent, requests/session, AI action mix, token input/output, image/audio count, retry rate, cache hit rate, provider rate limits, p50/p95, DB QPS, queue age, storage and backups.

## Procedure
1. State every assumption and separate *DAU* from concurrent users and requests per second.
2. Produce 1%, 5% and measured peak concurrency cases, including 1k/2k/5k DAU profiles.
3. Calculate monthly generation count and provider cost by model and tariff; include payment fees, storage, bandwidth, staff/ops if analyzing profitability.
4. Load test at API/queue layers using mocks; only run limited real-provider canaries with approved budgets.
5. Test character read, RAG prompt/stream, background image/audio bursts, database contention and webhook spikes.
6. Report p50/p95/p99, error rate, saturation, queue lag, spend/user, gross margin per tier, bottleneck and confidence.
7. Recommend **one bottleneck-driven change at a time**, retest and update report.

## Never claim
"5,000 DAU costs €35" or "90% of questions are identical" without actual telemetry. Cost estimates must show assumptions and ranges.

## Example
"Will one VPS handle 2,000 DAU with 20 RAG queries per player each week?"
