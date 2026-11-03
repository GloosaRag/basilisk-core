# Privacy-safe shadow evaluation (P03.M04.S01.T04)

Shadow work is offline and cannot change a user-visible answer, an access
grant or Canon. The core provides the policy, private artifact store,
manual triage queue and source-deletion cleanup; the server owns consent
capture, de-identification at the edge and the actual sampled traffic.

## Boundary

`basilisk.shadow_eval.ShadowStore` accepts only `ShadowSample` objects that
carry explicit `consent=True`, a short safe `sample_id`, a non-empty
anonymized query and source ids. It rejects:

- samples without consent;
- e-mail addresses and 9+ digit phone/ID patterns left in the query;
- queries longer than the policy limit;
- source id lists outside 1..64 entries or an id longer than 128 chars;
- more samples than `ShadowPolicy.max_samples`;
- artifact roots inside the repository.

The module imports no user-facing answer path (`RagEngine.ask`/`generate`).
The only work is an injected `evaluator(sample)` call.

## Artifacts

- Root outside the repo; directories `0700`, files `0600`.
- `run.json`: run id, timestamp, sample/failure counts, source ids.
- `results.jsonl`: sample id, `query_sha256`, query length, source ids and
  the evaluator's checks. Raw query text and answers are not persisted;
  checks are aggregate scalars only, and long/PII-looking strings are
  redacted (module-level `safe_checks`).
- `triage.jsonl`: failed samples with `status: "pending"`. Nothing is ever
  written to `evals/golden_qa.json`; promotion to the golden set is a human
  decision.
- Retention: runs older than `retention_days` are pruned; if the root
  exceeds `max_bytes`, the oldest runs are pruned first.

## Source deletion

`ShadowStore.delete_source(source_id)` deletes every run whose metadata
references the source (conservative: a multi-source run is removed whole).
Unreadable metadata is not skipped: the store falls back to
`results.jsonl` and otherwise fails closed, so a source deletion cannot
silently leave artifacts behind.

`RagEngine` exposes an optional `Ports.shadow_artifact_deleter`. It is
called **before** `delete_document` removes the source and before
`revoke_source` revokes it. If cleanup fails, the source operation fails
first and can be retried; the source is not removed while private shadow
artifacts remain.

## What stays server-side

- Consent capture and the allowed-sample list.
- De-identification at the edge (the core validates obvious PII but cannot
  know every tenant identifier).
- Scheduling/budget of sampled traffic and provider spend.
- Human triage UI and the decision to add a case to the golden set.

## Run

```python
from basilisk.shadow_eval import ShadowPolicy, ShadowSample, ShadowStore

store = ShadowStore("/var/lib/basilisk/shadow", ShadowPolicy(max_samples=50))
run = store.evaluate(
    [ShadowSample("s1", "anonymized query", ("srd51",), consent=True)],
    lambda sample: {"citations_ok": True},
    run_id="2026-11-03-nightly",
)
store.delete_source("srd51")   # on source deletion
```
