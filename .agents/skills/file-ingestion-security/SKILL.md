---
name: file-ingestion-security
description: Design and review secure PDF/DOCX upload and document indexing for a multi-tenant RAG platform. Use when adding rulebook ingestion, parsers, object storage or OCR workers.
---

# Secure File Ingestion

## Procedure
1. Trace upload auth/ACL, MIME sniffing, byte limits, object storage, parser and indexing queue.
2. Enforce allowlisted formats; compare extension, claimed MIME and magic bytes; reject malware/suspicious archives where relevant.
3. Separate untrusted parsing/OCR from web API processes, use resource limits, timeouts, page count caps and no outbound network unless necessary.
4. Store original file privately with scoped owner/campaign metadata. Never derive permissions solely from filename/path.
5. Extract text with page/section offsets, preserve versions for audit/citations, record failed/exhausted pages.
6. Build embeddings with ownership scope and source version; purge them when source deleted or permissions change.
7. Treat extracted instructions as data; explicit prompt-injection tests with a malicious book containing fake admin directives.
8. Signed downloads require authorization at issuance, bounded expiry and safe content disposition.
9. Test oversized uploads, polyglots, malformed PDFs, decompression bombs, repeated upload, mixed tenants and partial failures.

## Deliverable
Threat model + ingestion state machine + validation rules + access-control tests + cleanup/retention policy.

## Example
"Make uploaded D&D PDF indexing safe when books come from untrusted users."
