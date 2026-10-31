# Exact vector backends — P03.M03.S01.T01

Measured 2026-10-31. [Numeric artifact](vector-stores-exact.json),
[harness](../../evals/vector_stores.py), [decision](../adr/0009-vector-backend.md).
No production adapter or default was switched by this experiment.

## Fixture and method

Read-only original format2 build20261027T182445-43e923:2643 SRD5.1 rows,
384-dimensional unit E5 vectors. Duplicate into two synthetic workspaces with
one notebook each:5286 rows total. Visibility, edition, version and validity
labels are synthetic ACL test facts, not claims about actual D&D rules.
Default eligible pool1639 rows. All backends have identical ordered rows,
metadata, vectors and33 preencoded golden query vectors; artifact hashes agree.
Translation, embedding, gate and generation time are excluded. This measures
serving parity, not answer quality or RU handbook coverage.

Same Apple M1 Max host,32GiB RAM; native arm64 clients. Docker VM10 CPUs,
8,319,504,384 bytes; each server capped2 CPUs/2GiB, native Linux arm64.
This is a native-versus-loopback-Docker topology comparison, not a bare-metal
CPU equivalence claim. Client BLAS/OMP/MKL/Accelerate threads fixed1.
Chroma1.5.9 uses filtered PersistentClient.get plus numpy cosine; its unused
HNSW storage exists but query() is never used. Qdrant1.20.0 forces exact=true,
m=0 and11 payload indexes. PostgreSQL18.6/pgvector0.8.7 has metadata B-tree,
no ANN index and a bounded16-connection reusable pool; psycopg3.3.6.
Image digests are pinned in the numeric artifact. PostgreSQL16 production
compatibility is not established by this PostgreSQL18 experiment.

All four reuse the actual core BM25/RRF, filtered pools and original metadata.
No native Qdrant sparse or PostgreSQL full-text scoring equivalence is claimed.
Warm tests use one authorized pool,33 queries repeated3 times,99 requests per
mode at1/4/16 threads; per-request p95 includes scope filtering and transport.
These are closed-loop read-concurrency measurements, not sustained API SLOs,
concurrent writers, many distinct ACL caches or a DAU-to-server estimate.

## Results

Milliseconds; warm BM25 cache. Complete p50/p95/throughput samples in JSON.

| Backend | Dense p95 C1 / C4 / C16 | Hybrid p95 C1 / C4 / C16 | Delete ACK |
|---|---:|---:|---:|
| Current format2 exact |5.94 /40.00 /142.80|11.33 /62.68 /236.97|95.14|
| Historical ChromaExact |163.12 /849.97 /4131.43|138.60 /745.95 /3870.08|455.06|
| Qdrant exact |2.51 /4.59 /29.78|10.49 /37.54 /164.78|99.13|
| pgvector exact |10.67 /42.12 /187.93|22.82 /40.71 /123.45|7.16|

All33 queries: minimum/mean dense and hybrid overlap@10=1.0 for all stores.
All16 initial scope checks: lexical membership/order and dense isolation pass.
Empty/unknown sources, foreign workspace/notebook/system, visibility, edition,
exact version, content and explicit dates remain conjunctive/fail closed.
Deleting alpha+srd51 is acknowledged before reads; beta remains intact.
All four pass30 fresh-process checks of full pool text/metadata/order and dense
top10 membership across public/DM/edition/version/date/content slices.

Fresh processes after deletion load2643 retained rows,1639 eligible beta.
Parent-observed first dense response, including uv/interpreter/imports:
exact220ms, Chroma529ms, Qdrant252ms, pgvector246ms. No OS cache purge.
Server restart plus fresh-process first dense: Qdrant470ms, PostgreSQL492ms;
both pass the same30 persistence checks. An initial restart probe addressed
an obsolete Docker ephemeral port; the driver refreshed its owned mapping
before the successful measurements. This was a harness endpoint failure,
not a passed recovery check. Client internal open times and later oracle
validation time are recorded separately; no process-cold/model-cold SLO claim.

Client RSS before loading the validation oracle: exact84,164,608bytes,
Chroma184,320,000, Qdrant69,419,008, pgvector68,845,568. These are post-delete
fresh client processes. Server cgroup current after restart: Qdrant146,182,144,
PostgreSQL48,046,080bytes, including cache; different accounting from host RSS.
Final Qdrant build peak was not captured; a pre-fix nested-payload reference
is explicitly separate. Warm harness peak includes fixtures/oracle/builds/
BM25 caches and is not isolated production-store RAM. Persisted disk:
exact22,756,359bytes(two snapshots), Chroma48,331,564bytes, Qdrant27,580KiB,
PostgreSQL80,748KiB(full cluster/WAL/catalogues, not vector-table-only).
These scopes are deliberately not added into a fictitious comparable total.

Hosted cost=$0, existing E5 vectors reused. Infrastructure/storage/HA/backup
USD remains unpriced: deployment tariff, production mix and retention are
unknown. Qdrant adds a service/volume/backup procedure; pgvector can share an
existing PostgreSQL service but needs extension/migration/restore and capacity
validation. Chroma remains an optional migration dependency. Exact adds no
service or runtime dependency; it replicates index/BM25 RAM per process.

## Integrity findings and reproduction

Independent review required full retained metadata rather than merely a beta
count, and rejected libpq hostaddr/PGHOSTADDR routing overrides. The final
probe compares against the actual fixture oracle; explicit safe hostaddr now
prevents environment overrides. Qdrant's nested numeric payload changed bbox
precision. Original metadata is now serialized JSON and decoded losslessly;
Qdrant performance was rerun after that fix. The hot timing path for the
other stores is unchanged by stricter fresh-process checks. No earlier failed
probe or preliminary Qdrant payload result is counted as final acceptance.

```bash
# Original/shared source data is read-only; BUNDLE must be a new private path.
BASILISK_DATA_DIR=/path/to/original/data HF_HUB_OFFLINE=1 \
  uv run python evals/vector_stores.py --prepare --bundle "$BUNDLE"
# Use disposable loopback-only Qdrant/PostgreSQL containers, pinned digests
# from JSON,2CPU/2GiB; provide benchmark-only DSN/URL via environment.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
MKL_NUM_THREADS=1 uv run --with chromadb==1.5.9 \
  --with 'psycopg[binary]==3.3.6' python evals/vector_stores.py \
  --bundle "$BUNDLE" --backend exact --output exact.json
# Repeat --backend chroma / qdrant / pgvector with separate output files.
# They create a dedicated basilisk_benchmark collection/table; never aim
# at an existing application database. --probe reopens without writing:
uv run --with chromadb==1.5.9 --with 'psycopg[binary]==3.3.6' \
  python evals/vector_stores.py --probe --bundle "$BUNDLE" \
  --backend exact --output exact-cold.json
```

Private fixture, orchestration and raw measurements are under work/vector-bench/
15bbd0e8b30d4d2f894d30148fc5dbda outside the clone. Reports commit only numeric
facts/hashes/public eval IDs. No original book, passage, index, credential,
paid-provider call, baseline edit or backend change is part of this task.
