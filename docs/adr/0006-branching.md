# ADR-0006: Branches and releases (all three repos)

- **Status:** Accepted (2026-10-25)
- **Date:** 2026-10-25
- **Deciders:** product owner
- **Related:** TZ v2 S1.1, S1.2, F1.2; `docs/branching.md` (identical in
  glossa-core, glossa-server, glossa-client)

## Context

The first model ("development is a dead end", topic branches cut from
`main`, release-please computing versions after the merge) left
`main` at 0.1.0 after the "prod-v0.2.0" release, and release-please PRs
could not trigger CI. The team is small and works on `development` daily.

## Decision

- `development` = build and test; `main` = production.
- Tasks land on `development` (topic branch or, agreed for now, a direct
  commit naming the TZ task id).
- Release: `release/prod-vX.Y.Z` cut from `development` → version bump +
  CHANGELOG → PR into `main`, merged by a human → tag `vX.Y.Z` on the merge
  commit → back-merge `main → development`. Hotfix: `hotfix/<slug>` from
  `main`.
- The tag publishes the server and client images (S11.2); the server pins
  core tags.
- `promotion-policy` CI rejects other directions into `main`.

## Alternatives

- release-please: versions computed after the merge clashed with a reviewed
  release branch; removed from all repos.
- Trunk-based with feature flags: no flag system yet; revisit when the team
  grows.

## Consequences

- Every release has a frozen, reviewed scope and a tag the other repos can
  pin (core v0.1.0 … v0.4.0 so far).
- Branch protection needs a paid plan for private repos; until then the
  policy check is visible but not enforced by GitHub.

## Amendment 2026-10-27: core pre-releases

- **Context:** under Master ТЗ v2.0 almost every P01 task changes core and
  server together. A production release per task meant a PR into `main`
  per task, while nothing is deployed before P12 (DEC-17).
- **Decision (owner):** the core publishes pre-release tags
  `vX.Y.Z-rc.N` on `development` for the server to pin; production
  releases `vX.Y.Z` go through `main` once per phase gate, for all three
  repos. Rules: `docs/branching.md`.
- **Impact:** the P00 rule "the server pins a published, immutable core
  artifact" still holds — a tag plus the commit hash in uv.lock;
  basilisk-server `tests/test_core_pin.py` accepts `-rc.N`. Core PR #45
  (v0.7.0) was closed unmerged; v0.7.0 ships at the P01 gate.

