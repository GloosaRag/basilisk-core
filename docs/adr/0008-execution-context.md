# ADR-0008: Every core call runs inside an ExecutionContext

- **Status:** Accepted (2026-10-27)
- **Deciders:** product owner, core maintainers
- **Related:** Master ТЗ v2.0 P01.M01.S01.T01, §4.2 INV-01/02/03/12/16,
  §4.3; ADR-0007 (notebooks); basilisk-server ADR-0007 (DEC-01, DEC-10)

## Context

The scope of a query was `SearchRequest.notebook`, where `None` meant
"the shared library". A caller that forgot the notebook got the library
instead of an error; the server never leaked only because every route
remembered to fill the field. The ТЗ requires the scope to be computed by
the server and passed to the core as a mandatory immutable parameter
(INV-01: no scope is not "search everywhere"). Separately, provider and
retrieval failures were wrapped as `f"{type(e).__name__}: {e}"` and
chained: an SDK error that echoes a request URL with `?key=…` would carry
the key into the message and the logged traceback (INV-16).

## Decision

- **`ExecutionContext` is required** (keyword, no default) by every data
  call of `RagEngine`: `search`, `ask`, `ask_stream`, `brief`, `ingest`,
  `list_documents`, `delete_document`. Missing or not a context →
  `TypeError` before any work.
- **Contents:** `workspace` (tenant id — keys caches and logs, grants
  nothing), `corpus: AuthorizedCorpus` (`library` or one `notebook`, plus
  optional `sources`), `budget: ExecutionBudget` (`max_k`, `deadline_s`),
  `trace: TraceContext` (`request_id`, `job_id`). Frozen, `extra="forbid"`,
  JSON- and pickle-safe (job payloads). `fingerprint()` = hash of
  workspace + corpus for cache keys.
- **Rights stay in the server.** No principal, role or capability in the
  core: the server decides, the core executes inside the corpus it is
  given (DEC-01). `Principal` / `TenantScope` live in basilisk-server.
- **The request can only narrow the grant.** `req.notebook` must equal the
  corpus notebook (else `ScopeError`, code `SCOPE_VIOLATION`, before
  retrieval); `req.sources` is intersected with `corpus.sources`; `k`,
  `gate_k`, `max_passages` above `budget.max_k` → `ScopeError` (see
  Budget below). Document calls take their notebook from the corpus
  (`list_documents(context=)`, `delete_document(doc_id, context=)`).
- **Keys stay out.** Keys travel only as `Credentials` (presence-only
  repr). Wrapped errors are redacted (`[redacted]` for every key value of
  the call) and, when the original text held a key, not chained.
- `request_id=` is removed from the facade; it is `context.trace.request_id`.
- The CLI uses `ExecutionContext.local()` (workspace `local`, the
  library). `evals/run.py` calls `pipeline.retrieve()` below the facade and
  is not affected.
- **Budget:** an explicit `k` / `gate_k` / `max_passages` above `max_k` is
  refused; a default above it is capped (`BriefRequest.max_passages` 24,
  intent k/width). `deadline_s` and a caller's `CancelToken` combine: the
  earlier deadline wins, cancelling the caller's token still stops the call
  (`CancelToken(parent=)`).
- **Redaction:** plain and URL-encoded key values of the call's
  `Credentials`; the wrapped error is raised after the except block, and
  when the original text held a key it keeps no cause, no context and no
  frames of the original (frame-capturing tools such as Sentry cannot
  reach it).

## Alternatives

- **Optional context, `None` = today's behavior.** Rejected: fails the
  acceptance ("a call without scope is refused") and keeps the silent
  default this ADR removes.
- **Principal and capabilities in the core.** Rejected: two places would
  check rights and drift apart; the ТЗ assigns rights to the backend.
- **Keys inside the context.** Rejected: the context must be loggable,
  cacheable and storable in a job payload.

## Consequences

- Breaking change of the facade → core **v0.7.0**; basilisk-server builds
  the context per route (owned notebook → its corpus, public routes → the
  library) and maps `SCOPE_VIOLATION`.
- No behavior change without a budget: `max_k` defaults to `MAX_K` (50),
  above every intent default. Evals on the change: PASS 24 / FAIL 15 /
  SKIP 2, SAME 37 BETTER 2 REGRESSION 0. Tests: 637 OK (12 new contract
  tests in `tests/test_engine_scope.py`, 13 in `tests/test_context.py`).
- Not yet: a corpus of a notebook **plus** chosen public library versions
  (§4.3) — a notebook query still never sees the library (ADR-0007);
  added when a task needs it.
