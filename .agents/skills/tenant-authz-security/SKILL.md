---
name: tenant-authz-security
description: Audit and implement campaign-scoped multi-tenant authentication and authorization. Use for role permissions, documents, DM-only notes, media URLs, resource IDs, and cross-user data isolation.
---

# Multi-tenant Authorization & Privacy

## Threat model
Assets: private uploaded books, NPC secrets, DM memory, characters, user identities, subscription usage and generated media. Trust boundaries: browser, API, DB, RAG, background worker, third-party providers.

## Required steps
1. Discover existing auth/session implementation and resource membership model.
2. Build authorization matrix: platform role × campaign role × resource × action × visibility.
3. Enforce checks in server application service and **data retrieval query**, not only client or AI prompt.
4. Attach principal/tenant scope to background jobs; worker must revalidate permissions where appropriate.
5. Segregate public SRD from private user uploads; cache only within safe scope and source version.
6. For signed file URLs use bounded expiry, permission check at issuance and non-guessable object keys.
7. Test withdrawn membership, DM-to-player downgrade, rogue UUID, cross-campaign memory retrieval and nested object leaks.
8. Document audit log fields; never log secrets or unredacted private source text unnecessarily.

## Security release gate
No known reproducible unauthorized read/write across users or campaigns. If unresolved, block release and provide file/line PoC with safe test data.

## Example
"Can a player access a DM-only NPC secret through the chat/RAG endpoint?"
