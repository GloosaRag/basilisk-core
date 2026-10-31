# Format2 checkpoint, replay and cutover

Local operator control plane, P03.M03.S01.T03. No HTTP endpoint or deployment
step. The selected backend remains format2 ExactStore; every query keeps its
existing facade/pipeline. Tested with three core host processes on one local
POSIX filesystem. Independent hosts/NFS/cloud filesystem semantics are not
qualified. No production RPO/RTO, power-loss or offsite restore is asserted.

## Adoption and backup prerequisites

Legacy/unsealed format2 behavior and live manifest keys remain compatible.
Explicit `index --checkpoint` adopts protected mode. Before first adoption,
verify the active corpus/model/quality and that source-access.json is intact
and current. A never-used legacy ledger may be initialized empty; the tool
cannot infer tombstones already lost before adoption. Existing tests and
legacy indexes are not silently reinterpreted as sealed. Fence/upgrade every
writer before adoption: an old writer can publish an unsealed build that new
readers reject. Upgrade all readers too before claiming protected guarantees;
understanding the old pointer layout does not enforce new integrity/ledger
checks. Backend pin/deployment changes are a separate rollout, not performed here.

Protected state consists of:

- index/meta.json: existing live-pointer schema; select its build identity.
- index/manifests/BUILD.json: immutable authoritative checksums, source scope/
  epoch/group hashes, global chunk order, probes and model/source provenance.
- index/.sealed and current index/source-access.json: required protection and
  monotonic revocation state. Missing ledger fails closed; no automatic reset.
- index/checkpoints/BUILD/: explicit independent full checkpoint, private
  directory, outside normal live-build GC. Includes chunks, vectors and sealed
  manifest. Live builds retain their usual current+previous retention.

Back up the current pointer, its authoritative catalog, protection marker,
**latest** ledger, original/versioned sources and desired full checkpoints
as one operator-verified set. Checkpoints do not snapshot/roll back the ledger.
Copy this set to encrypted offsite storage under the deployment's own backup
policy; a same-volume checkpoint is not an offsite backup. Tools detect missing
state, not freshness/authenticity of an operator-supplied stale ledger. Never
restore historical revocation state to make an old checkpoint pass.

## Commands

Set BASILISK_DATA_DIR to the intended local volume and use its configured
encoder. The following commands write that selected volume. Read the current
build identity from meta.json; every maintenance operation requires it.
Use a cached encoder (`BASILISK_HF_OFFLINE=1`) to avoid downloads during replay.

```bash
basilisk index --checkpoint --expect-build CURRENT
basilisk index --replay-build CHECKPOINT --expect-build CURRENT
# Previous command prints STAGED and leaves CURRENT active.
basilisk index --activate-build STAGED --expect-build CURRENT
# Roll back only a verified same-effective-corpus build:
basilisk index --activate-build PREVIOUS --expect-build STAGED
```

Replay re-encodes versioned chunk text and preserves IDs/full metadata/model
and parser provenance. Count, byte hashes and sampled exact retrieval are
checked; sample top-k overlap must be at least0.95. Retained vectors generate
probes of the currently eligible subset, but replay embeddings come from
chunks. If checkpoint vectors are also lost, stored probes are the fallback;
if they cannot cover retained sources, replay fails rather than asserting
quality. Use intact source evidence and qualify a newer checkpoint.

The shared process lock plus flock serializes replay/upsert/delete/cutover.
Long replay holds the writer lock; schedule maintenance with ingestion paused
when writer delay is unacceptable. Readers keep serving immutable snapshots.
Staged live builds can be collected by a later ordinary writer; explicit full
checkpoints are retained. A stale expected build aborts; inspect the new
corpus and repeat qualification rather than forcing over another writer.

Activation verifies all target files, effective source hashes/order/versions,
model/provenance and the current revocation ledger. Different/newer corpus
cannot be replaced by an old checkpoint. Direct rollback containing revoked
sources is rejected. Replay can remove revoked rows/manifest entries while
matching the current effective corpus, without restoring the old ledger.
A retained checkpoint plus current catalog can restore missing live data;
missing current pointer/catalog/ledger requires restoring authoritative control
state first. The tool does not guess which corpus or permissions were current.

## Verify and handle failures

Before promotion qualify the staged build on an isolated copy with the fixed
golden dataset/baseline and representative scoped requests. After the switch,
all consumers must open the same build and agree on count/source IDs/checksum;
exercise retrieval and revocation in their normal scopes. Current status DTO
reports count/readiness, not a newly deployed version endpoint.

A failure before os.replace leaves the previous pointer. A process killed
after replace leaves a complete new snapshot. Files/archive/catalog and
pointer are fsynced in order. A directory-sync error after replace is an
uncertain acknowledgement: inspect actual meta.json before retrying. Do not
assume an error means the old version stayed active. No mixed build is valid.
Do not hand-edit chunk/vector data to repair a sealed build. Use replay or
restore an intact checkpoint. Corrupt catalogs, hashes, JSON shapes, missing
ledger, wrong model and unexpected active version abort without silent fallback.

## Reproduce the local qualification

The repository includes a runnable multiprocess/SIGKILL harness. Use an intact,
quiesced read-only SRD reference data directory and a separate scratch root:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/verify_index_replay.py \
  --source-data /path/to/reference/data --output-root /path/to/scratch \
  --query "How does grapple work?" --expected-source srd51 --expected-rows 2643
```

It copies source data/control state into a new UUID directory, loads the cached
E5 model, starts two core consumer processes plus worker, stages replay and
kills the worker before/after the pointer rename. It checks version/hash/IDs,
rollback/forward, pinned readers and a contending writer. It never writes the
source directory or calls a hosted provider. Preserve generated verification.json;
fixture data/logs remain local. This is core host qualification, not deployed HTTP.

Acceptance evidence: [P03.M03.S01.T03](../verification/P03.M03.S01.T03.md).
