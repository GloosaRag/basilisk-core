---
name: security-review
description: Perform a focused security review for SaaS, AI/RAG, uploads, subscription billing and tenant data access. Use before merging sensitive changes, release hardening, threat modeling or investigating a vulnerability.
---

# Security Review (OWASP ASVS + LLM Top 10)

## First
Identify changed files and attack surfaces. Trace authn -> authz -> DB scope -> external provider -> response. Do not execute attacks against production systems. Use test data and authorized environments only.

## Checklist
- Auth/session: cookie flags, CSRF, token expiry/revocation, brute-force rate limit.
- BOLA/IDOR/BOPLA: tenant and field access for `campaign_id`, `document_id`, `job_id`, `character_id`, DM notes.
- Injections: SQL parameterization, XSS/markdown sanitization, command/template injection, upload validation, SSRF.
- Supply chain: dependency vulnerabilities, lockfiles, secret scanning, least privilege.
- LLM: direct/indirect prompt injection, untrusted PDF instructions, retrieval ACL, poisoned embeddings, output schema verification, excess agency and budget exhaustion.
- Billing: signature verification, webhook replay/out-of-order, duplicate credit charge, free-tier bypass.
- Media: signed URL expiry, permissions at issuance, MIME spoofing, malicious PDFs and unsafe parser behavior.
- Ops: prod secret exposure, logs with prompts/keys, insufficient backup/restore, admin action audit.

## Deliverable
Rank findings by severity: **Critical / High / Medium / Low**. For each: exact path/line, exploit preconditions, realistic impact, safe reproduction, suggested smallest fix, required regression test. Distinguish confirmed finding from unverified suspicion. Suggest blocking release on confirmed Critical/High findings affecting data/billing.

## Example
"Review this AI rulebook upload PR for cross-tenant leaks, prompt injection and SSRF."
