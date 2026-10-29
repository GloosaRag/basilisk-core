# CLAUDE.md — basilisk

System prompt for Claude Code. Directives for the agent, not human
onboarding. The shared rules for every agent live in `AGENTS.md` and are
imported below — they apply in full. This file only adds what is specific to
Claude Code.

@AGENTS.md

---

## C1. codegraph from Claude Code (CLI via Bash, no MCP)

- Run codegraph through Bash: `codegraph explore "<question>"` is the first
  call for any "how does X work" / feature / bug question (`AGENTS.md` §4).
- `.claude/settings.json` pre-allows the read-only codegraph subcommands, so
  they need no permission prompt. `codegraph init` / `index` / `uninit` are
  not pre-allowed — ask first.
- A `PostToolUse` hook runs `codegraph sync -q` after every Edit/Write, and a
  `SessionStart` hook syncs once per session, so the graph matches the disk.
  If `codegraph` is not installed the hooks are silent no-ops — say so and
  suggest `npm i -g @colbymchenry/codegraph && codegraph init`.
- Do not add a codegraph MCP server or run `codegraph install`.

## C2. Skills (`.claude/skills/` → symlinks to `.agents/skills/`)

| Skill | Use |
|---|---|
| `prd` | Write a PRD → `docs/prd/prd-<feature>.md` |
| `create-plan` | PRD → phased, test-first task list → `docs/tasks/tasks-<prd>.md` |
| `code-review` | Dispatch a read-only reviewer subagent before a PR |
| `git-commit` | Conventional commit from the diff (only when asked to commit) |
| `caveman`, `caveman-commit`, `caveman-review`, `caveman-help`, `caveman-compress` | Terse output modes. `caveman-compress` rewrites a file in place — never run it on `AGENTS.md`/`CLAUDE.md`/`ARCHITECTURE.md` without the user's OK |
| `ub-mode` | Uncle Bob's reduced principles (`unclebob/ub-mode` @ 57a8bdd, copied verbatim): make it work → make it right → practice. Where it differs, `AGENTS.md` wins: commit and push only when asked, to `development`, never `main`; its crapper/dryer/mutator tools are not installed here — say so instead of claiming those gates passed |

**Use the skills on every development task (owner, 2026-10-29).**
- Before writing or changing code, load `ub-mode` and follow it.
- Load the TTRPG-pack skill for the area being changed (below), in the pack's order.
- `security-review` when auth, keys, uploads, billing or tenant data change.
- `test-and-release-gate` before calling a task done; `code-review` on the
  finished change; `git-commit` for commits. Larger features: `prd` →
  `create-plan`.
- Name the skills used in the task's handoff/evidence. Skills are guidance,
  not permission: the approval gate and `AGENTS.md` still win.

Edit skills in `.agents/skills/` (shared with Codex/OpenCode); never replace
a symlink in `.claude/skills/` with a copy.

TTRPG architecture pack (project instructions, not code; review findings
against the real code): `repository-architecture-audit`,
`architecture-decision`, `fastapi-core-backend`, `api-and-data-contracts`,
`tenant-authz-security`, `ai-rag-safety`, `file-ingestion-security`,
`rules-engine-determinism`, `jobs-credits-billing`, `devops-observability`,
`load-and-cost-modeling`, `security-review` (shadows the built-in one of
the same name), `test-and-release-gate`, `frontend-ux-contracts`. Order:
audit -> architecture-decision -> domain skill -> security-review ->
test-and-release-gate. Spec: `docs/TZ_TTRPG_Core_Architecture_RU.md`
(core repo).

## C3. Subagents (Agent tool) — type, model, scope

**Lesson:** a text instruction in a prompt ("research only, don't edit") is
not a permission boundary. If a subagent has Edit/Write it can and sometimes
will implement things nobody approved, skipping the user's plan checkpoint.
Restrict the *capability*, not just the intent.

- Pure find / explain / research (codegraph navigation, reading code, fact
  gathering before a plan, reviews) → `subagent_type: "Explore"` or
  `"Plan"`. Both lack Edit/Write by construction.
- Work that edits files → `general-purpose` / `fork`, and only **after** the
  user approved the plan (`AGENTS.md` §8.4). Never ask one subagent to
  "research and implement" in one call — that erases the approval checkpoint.
- `fork` when the subagent needs this conversation's context; otherwise a
  fresh agent with a complete brief.
- Model: research/lookup subagents use the default model. Subagents that
  write code or judge architecture/rule compliance use a model no weaker
  than the main session's. A second-opinion reviewer may deliberately use a
  different model.
- Size: one service/module per call. "Explore everything" with an unbounded
  budget is where agents slide from researching into doing.
- Every subagent prompt for this repo says: navigate with the codegraph CLI,
  never print secrets, never run ingest/index.

## C4. Permissions and settings

- `.claude/settings.json` (committed): shared allow-list of read-only and
  test/eval commands + the codegraph hooks. No MCP servers.
- `.claude/settings.local.json` (gitignored): personal overrides.
- Allowed ≠ approved: the approval gate (`AGENTS.md` §8.1) still applies to
  any step that changes files or state, even if the command is pre-allowed.

## C5. Checklist additions for Claude

- Did every research subagent run as `Explore`/`Plan`?
- Did the codegraph hooks run (or did you tell the user codegraph is missing)?
- Is the final report limited to results you actually saw?
