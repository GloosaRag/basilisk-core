# Branching and promotion

`development` is where we build and test; `main` is production. Work flows
one way: development -> release branch -> main -> tag. Same model is
intended for `basilisk` (core), `basilisk-server` and `basilisk-client`
(decision 2026-10-25; replaces the earlier "development is a dead end"
model, which assumed topic branches cut from `main`).

```
task commits / topic branches ──▶ development          build + test (CI, eval gate)
dependabot/*                  ──PR──▶ development      dependency updates
release/prod-vX.Y.Z (cut from development) ──PR──▶ main   production release
hotfix/<slug> (cut from main) ──PR──▶ main             incident
main                          ──merge──▶ development   back-merge after release/hotfix
```

- **`development` = development and test environment.** Every task lands
  here first — a topic branch `feature|fix|chore|ci/<slug>` merged by PR, or
  (agreed for core, server and client while the team is small) a direct commit with the
  task id in the message. CI (`test`, `secrets`) runs on every push; the
  retrieval eval gate (`evals/run.py`) runs locally for retrieval changes.
  Keep `development` releasable: unfinished work stays behind a flag or on
  its topic branch.
- **`main` = production.** It only receives release branches and
  hotfixes — never a direct push and never `development` itself, so the
  scope of every release is frozen and reviewed. Versions are bumped by
  hand on the release branch (no release-please: a bot computing versions
  after the merge clashed with this flow).
- **Releasing:**
  1. cut `release/prod-vX.Y.Z` from `development` (Actions → Create governed
     branch, base `development`, or `git switch -c release/prod-vX.Y.Z
     origin/development`);
  2. on it: bump the version, update `CHANGELOG.md`, only fixes after that;
  3. PR `release/prod-vX.Y.Z → main`; a human reviews and merges — this is
     the production gate;
  4. tag `vX.Y.Z` on the merge commit in `main` (basilisk-server pins core
     tags);
  5. back-merge `main → development`.
- **Core pre-releases (decision 2026-10-27).** Until a phase gate the
  server needs core changes faster than production releases make sense
  (nothing is deployed before P12). After a core task the server depends
  on: on `development`, bump the core version to `X.Y.Z-rc.N` (PEP 440
  `X.Y.ZrcN`), add the CHANGELOG entry and tag `vX.Y.Z-rc.N` on that
  commit — no release branch, no PR into `main`. basilisk-server pins the
  rc tag (uv.lock records its commit hash). The production release
  `vX.Y.Z` goes through `main` once per phase gate, for all three repos
  together. Only the core gets rc tags: a server or client tag `v*.*.*`
  would publish an image.
- **Hotfix:** `hotfix/<slug>` from `main` → PR to `main` → tag a patch
  version → back-merge `main → development`.
- **Where is my task?** Labels set by `promotion-labels`:
  `label:in:development -label:in:production` = merged, not yet released.

Enforcement: `promotion-policy` is a CI check on every PR to `main` and
`development`. Making it (and CI) *required* needs branch protection /
rulesets, which GitHub offers for private repos only on paid plans; until
then the check is visible on every PR but merge is not blocked by GitHub.
