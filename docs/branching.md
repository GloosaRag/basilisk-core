# Branching and promotion

Same model in `ragout` (core), `ragout-server` and `ragout-client` (modeled on the MBPAS
server/client repos, without a staging stand for now).

```
feature|fix|chore|hotfix|ci/<slug>  ──PR──▶  development      regular task (integration)
dependabot/*                        ──PR──▶  development      dependency updates
main                                ──PR──▶  development      back-merge after a release
release/prod-vX.Y.Z                 ──PR──▶  main             planned production release
hotfix/<slug>                       ──PR──▶  main             incident
release-please--*                   ──PR──▶  main             version bump + CHANGELOG
```

- **`main` = production.** Only release branches, hotfixes and the
  release-please PR merge into it.
- **`development` = integration, dead-end.** Every task lands here first
  and CI runs on it, but it never merges anywhere. Unfinished work there
  cannot leak into a release.
- **Topic branches start from `main`** (or stack on another topic branch),
  never from `development`. Names: lowercase `feature|fix|chore|hotfix|ci/<slug>`.
  Create them with **Actions → Create governed branch** or locally:
  `git switch -c feature/<slug> origin/main`.
- **Releasing:** cut `release/prod-vX.Y.Z` from `main` (governed branch),
  merge the finished task branches into it (regular merge), open
  `release/prod-vX.Y.Z → main`, then back-merge `main → development`.
  In the server and client, release-please then opens the version/CHANGELOG
  PR on `main`. The core has no release-please yet: its version tag
  (`vX.Y.Z`, which ragout-server pins) is cut by hand from `main`.
- **Hotfix:** `hotfix/<slug>` from `main` → PR to `main`; then back-merge
  `main → development` (the policy check reminds you).
- **Where is my task?** Labels set by `promotion-labels`:
  `label:in:development -label:in:production` = merged, not yet released.

Enforcement: `promotion-policy` is a CI check on every PR to `main` and
`development`; `CI` (`test`, `secrets`) runs on the same PRs and on pushes
to `main` / `development` — `evals/run.py` still runs locally as AGENTS.md
requires. Making it (and CI) *required* needs branch protection /
rulesets, which GitHub offers for private repos only on paid plans; until
then the check is visible on every PR but merge is not blocked by GitHub.
