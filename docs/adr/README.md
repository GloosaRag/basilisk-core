# Architecture decision records — core

Format: context → decision → alternatives → consequences, with numbers.
ADR-0001 (three-repo split) lives in ragout-server / ragout-client.

| ADR | Status | Topic |
|---|---|---|
| [0002](0002-domain-adapters.md) | Accepted | Domain adapters: contract, registry, entry points (C2.1) |
| [0003](0003-numpy-pin.md) | Accepted | fasttext removed; numpy stays < 2 until a measured upgrade (C1.5) |
| [0004](0004-index-store.md) | Accepted | Index builds served from memory, atomic switch, no Chroma (C5) |
| [0006](0006-branching.md) | Accepted | Branches and releases — same in all three repos (S1.2) |
| [0007](0007-notebook-documents.md) | Accepted | Notebooks and uploaded documents in the core index (A4.2, A4.3, A10.1) |
| [0008](0008-execution-context.md) | Accepted | Every core call runs inside an ExecutionContext; keys redacted from errors (P01.M01.S01.T01) |
| [0009](0009-vector-backend.md) | Accepted for development | Keep one format2 exact backend after measured Chroma/Qdrant/pgvector comparison (P03.M03.S01.T01) |

## Backlog (TZ v2 §8.1)

| Planned | Phase | Topic |
|---|---|---|
| 0005 | Ф1 | Structured citations and passage envelopes (C9.3) |
| — | Ф3 | Reranker; Qdrant; embedding model; contextual enrichment; tables (Docling) |
