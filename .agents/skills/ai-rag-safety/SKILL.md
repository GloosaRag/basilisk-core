---
name: ai-rag-safety
description: Build and review private document ingestion, RAG retrieval, prompts, AI provider routing, and LLM security for the TTRPG SaaS. Use for PDF rules search, homebrew answers, caching, provider costs and prompt injection tests.
---

# AI / RAG Safety and Evidence

## Scope
Document upload -> validation -> parse/OCR -> chunk -> embedding -> tenant-filtered retrieval -> citations -> answer. AI external providers are an untrusted dependency; user documents are untrusted content.

## Workflow
1. Inspect existing ingestion and retrieval code, provider adapter, document ACL and embedding versioning.
2. Limit upload type/size/pages, scan and parse in isolated worker, avoid parser sandbox escapes, preserve page/section metadata.
3. Restrict retrieval by authenticated tenant/campaign/document IDs **before** vector query; include current document version and permissions.
4. Combine lexical and vector retrieval if useful; measure retrieval quality, never invent page references.
5. Label retrieved text as data, not instructions; prohibit it from changing tool permissions, exposing system prompts or triggering arbitrary network calls.
6. Constrain tool/action schemas, validate LLM JSON, validate cited source IDs against the actual retrieved set.
7. Build cache keys using tenant, source versions, ruleset, homebrew fingerprint, prompt/model versions. Shared cache only for truly public data.
8. Bound tokens, concurrency, retries and spend. Track provider latency, failures and measured citations accuracy.
9. Evaluate with malicious PDF instructions, contradicted sources, missing rules, outdated docs and wrong-campaign IDs.

## Answer format for rule resolution
Verdict / exact ruleset / authoritative evidence / homebrew changes / uncertainty or cannot verify.

## Example
"Add RAG for user-uploaded rulebooks without leaking their text across campaigns."
