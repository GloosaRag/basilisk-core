# ADR-0009: Retain one format2 exact backend after comparison

**Status:** Accepted for development,2026-10-31, P03.M03.S01.T01.
Core acceptance follows the owner's recorded core-only ordering exception;
global P02.GATE, deployment and production-scale acceptance remain separate.

## Context

DEC-04 requires one measured storage choice rather than automatic migration
from historical ChromaExact to Qdrant(S1 A4.4) or pgvector(S3 ADR-003).
Actual current corpus is2643x384; read/write production mix, peak RPS,
per-replica memory budgets and multi-host topology are not established.
[Report](../reports/vector-stores-exact.md) measures all three candidates plus
current format2 on identical corpus/ACL/vectors on one physical host.

## Decision

Select **format2 ExactStore as the sole active/default backend**. Retain
ADR-0004 atomic immutable snapshots and exact numpy serving. Do not enable
Qdrant, pgvector, a second production vector store or ANN. This explicitly
supersedes both unconditional S1 A4.4 Qdrant migration and automatic S3
pgvector selection; neither is a hidden future default.

T02 hardens this accepted adapter's upsert/delete/search/sparse/count and
filter/version contracts. T03 proves replay, writer coordination and
multiprocess pointer/rollback behavior. T01 read tests do not close those
acceptance criteria or prove a multi-host production deployment.

## Options

- **Retain format2:** no migration/new service/dependency, stable metadata,
  existing scope/revocation and atomic build semantics; per-process RAM,
  Python scope-copy/GIL and shared-file writer coordination remain costs.
- **Qdrant exact:** strongest dense read concurrency in this experiment;
  payload filters and acknowledged deletes work after lossless original
  metadata serialization. Adds service/transport/volume/backup operations;
  sparse scoring and actual production ACL/writer integration unproven.
- **pgvector exact:** transactions and shared PostgreSQL operations, fastest
  measured delete and C16 hybrid; extension/schema/pool/restore work remains.
  Benchmark PostgreSQL18 does not prove deployed PostgreSQL16 compatibility,
  and shared application DB load/blast radius was not measured.
- **Historical ChromaExact:** parity passes, but repeated vector transfers
  and unused HNSW storage cost more; no reason to restore this dependency
  on the query path. Its server deployment is not evaluated here.

## Tradeoffs

Current exact hybrid p95 C1=11.33ms,C16=236.97ms. Qdrant=10.49/164.78ms,
pgvector=22.82/123.45ms, Chroma=138.60/3870.08ms. All dense/hybrid overlap@10
is1.0, with0 scope leaks and durable post-delete checks. Better isolated
concurrency does not establish a required migration: model/translation/judge
latency, multi-scope BM25 memory and real request mix are outside the timed
path. This decision favors the smallest change for the demonstrated scale,
while preserving the measured alternatives rather than claiming exact wins
all metrics. Resource domains/topology differ and are disclosed in the report.

Tenant scope/evidence filters and current source revocation remain mandatory
before ranking and disclosure. Consumer API/DTOs, IDs, chunking, embeddings,
CLI/server pipeline and default quality remain unchanged. No extra hosted AI
cost. Infrastructure dollars cannot be estimated without deployment inputs.

## Rollout

No storage migration or backend pin update in T01. Keep one selected format2
adapter; add contract evidence in T02 and actual replay/cutover in T03 before
claiming distributed readiness. Candidate dependencies remain benchmark-only.

## Rollback

No serving change to roll back in T01. For later adapter work retain the last
verified immutable build and its source IDs; T03 must demonstrate pointer
rollback and fencing before promotion. No dual-write production plan.

## Tests and observability

Compare actual ACL masks, full metadata, dense and shared BM25 membership,
empty/unknown selections, delete ACK and retained-tenant persistence.
Track production index count/dim, query mix/concurrency, per-stage p95,
per-scope cache size, replica peak RSS, writer wait/failures and delete
visibility. Preserve golden zero-regression and no ANN by default.

## Trigger to revisit

Re-run this fixed method on a representative production-sized versioned
corpus when an agreed datastore latency or replica memory budget is exceeded,
when independent-host reads/writes are required, or when writer/restore tests
cannot satisfy the actual deployment contract. First measure that contract
and profile; do not derive server count from DAU. Any replacement must retain
zero ACL leakage, exact/source metadata and golden quality, with a measured
cutover/rollback. ANN requires the separate exact-vs-served gate and owner
approval; this ADR does not grant it.

## Follow-up — T02 adapter contracts

P03.M03.S01.T02 retains the existing writer/read/sparse implementation rather
than adding an unused wrapper. Scoped count is additive to the internal
VectorStore protocol; consumers continue through basilisk.api. Dense/lexical
metadata outputs now copy nested structures to protect index/cache provenance.
Upsert/delete/filter/version contracts and real E5 PDF acceptance pass.
No payload-index service is applicable to this selected boolean-mask adapter;
ANN and native server sparse remain off. T03 coordination/cutover is separate.

## Follow-up — T03 local protected recovery

Explicit checkpoint adopts protected mode through immutable sidecars/catalog,
retained data checkpoints and required current ledger; live-pointer keys and
legacy semantics remain compatible. Replay stages from versioned chunks,
then same-effective-corpus expected-version cutover/rollback is explicit.
Three core processes, real E5 SRD replay and process-kill recovery pass on one
local POSIX volume. No HTTP/deployment, independent-host or offsite/power-loss
qualification follows from this evidence; see the recovery runbook.
