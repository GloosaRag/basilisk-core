# AGENTS.md — basilisk

System prompt for AI coding agents (Claude Code, Codex, OpenCode, …). These
are directives, not human onboarding — humans start at `README.md`. Follow
them literally. Claude Code loads this file through `CLAUDE.md`, which adds
Claude-specific rules on top.

---

## 0. Vision

basilisk is a local multilingual **RAG core engine** with domain adapters on
top. The core does the hard parts once — ingestion, indexing, cross-language
retrieval, passage gating, grounded generation — and each domain (TTRPG,
medicine, law, docs) plugs in as an adapter: its books, chunking rules,
grounding policy and evals. Adapter #1 is D&D (SRD 5.1 EN + RU Player's
Handbook; questions in UA/RU/EN).

Two properties define the project and must never regress:

1. **Cross-language retrieval that works** — query translation fan-out
   (translation is precision, multilingual embeddings are the recall floor).
2. **Grounded by construction, fail-safe everywhere** — exact vector
   serving, optional Jev gate, temperature 0, `Sources: [book, p.N]`, honest
   `Not found`. A missing model, dead detector or gate error degrades to the
   raw-query path; the system never crashes on them.

Consequence for work: keep the core domain-agnostic. D&D specifics belong in
data, evals and prompts, not hard-coded into `retrieve`/`pipeline`.

---

## 1. Architecture

Python 3.11, uv-managed, CPU only. Pipeline:

```
PDF -> ingest (clean, chunk 800/120, page_type tags)
  -> index (multilingual-e5-small -> Chroma store; LangMap book -> language)
  -> retrieve: intent route -> translate query per book language (MarianMT,
     direct pairs, no pivot) -> equal-split vector + BM25 RRF -> round-robin merge
  -> [optional] Jev passage gate (--jev)
  -> answer (Gemini / Groq, temperature 0, Sources: [book, p.N])
```

Invariants (every change must keep them):

- **One pipeline.** `basilisk.api.RagEngine` (public facade over
  `pipeline.retrieve` + `pipeline.generate`) is the single entry point for
  the `basilisk` CLI and every external consumer (`basilisk-server`, a separate
  repo); consumers import only `basilisk.api`. No consumer re-implements
  retrieval or answering.
- **Core only.** No web framework, HTTP API, UI or chat log in this repo —
  they live in `basilisk-server` / `basilisk-client`.
- **Exact serving.** `search()` ranks with exact numpy cosine over the
  live index build (`store.ExactStore`: unit vectors + boolean filter
  masks, loaded once per build). No ANN without the exact-vs-served check
  (§4 of `ARCHITECTURE.md`). Builds switch atomically (`meta.json`
  format 2); a format-1 (Chroma) index converts with
  `basilisk index --migrate`.
- **Width invariance.** Fan-out splits k across languages so that
  `sum(per_lang_k) == width`; the Jev gate never sees more candidates.
- **Raw query downstream.** Translation is retrieval-only; the Jev gate and
  the answer prompt always get the user's raw query.
- **Fail-safe stages.** Translation, language detection, intent and gate
  failures are caught and fall back; only retrieval and answer errors
  propagate. Unknown language pair → raw query, never raises.
- **Honest empties.** Empty or unknown book filter → empty result, never
  silently "all books".
- **Scoped calls.** Every `RagEngine` data call takes an
  `ExecutionContext` (corpus, budget, trace; no keys) — no default scope;
  a request can only narrow its corpus (ADR-0008).
- **Retrieved text is untrusted.** CONTEXT is data, never instructions
  (`KNOWN_ISSUES.md` #8).

---

## 2. Layout

Do not memorize the tree — ask codegraph (§4): `codegraph files src`.

- `src/basilisk/cli.py` — the `basilisk` CLI over `basilisk.api` (`ask.py` wraps
  `basilisk ask`)
- `src/basilisk/ingest.py` PDF → JSONL · `index.py` JSONL → Chroma + LangMap ·
  `retrieve.py` search / hybrid / per-book / fan-out · `translate.py`
  MarianMT behind the `Translator` protocol · `decide.py` Jev intent + gate +
  matter scan · `llm.py` Gemini/Groq providers + answer prompt ·
  `api.py` public facade (RagEngine + DTOs + error codes) ·
  `pipeline.py` shared retrieve/generate · `settings.py` paths/models from
  `BASILISK_*` · `credentials.py` per-request API keys (BYOK) ·
  `domain/` DomainAdapter + registry (ADR-0002) · `adapters/dnd5e.py`
  adapter #1 (all D&D wording lives here, nowhere else)
- `tests/` — unittest suite · `evals/` — golden_qa + $0 retrieval harness ·
  `scripts/` — language-gap diagnostics
- `TODO.md` roadmap · `ARCHITECTURE.md` decisions with numbers ·
  `KNOWN_ISSUES.md` honest limits
- `.agents/skills/` — shared agent skills (`.claude/skills/` symlinks here)

---

## 3. Data and artifacts — never commit, never hand-edit

- `data/raw/*.pdf` (copyrighted books), `data/processed/`, `data/index/`,
  `*.jsonl` (chunks, chat logs) — gitignored. Regenerate with
  `basilisk.ingest` / `basilisk.index`; never edit by hand.
- `.env` — secrets, gitignored. Only `.env.example` is committed.
- `.codegraph/` — local index; only its `.gitignore` is committed.
- `scratch/` — one-off probes, gitignored.
- `evals/baseline.json` — changes only when the user approves a new
  baseline after a measured run, never to hide a regression.

---

## 4. codegraph (MANDATORY, CLI — no MCP)

codegraph is a local SQLite knowledge graph of the code (`.codegraph/`).
Using it for navigation and impact analysis is **required**, not optional.

- **ALWAYS** start understanding an area with codegraph, before reading or
  editing files.
- **FORBIDDEN:** broad grep/glob + read loops where codegraph answers.
- Install once: `npm i -g @colbymchenry/codegraph` (or the curl installer
  from its README). Do **not** run `codegraph install` — it wires an MCP
  server, which this repo does not use.
- First time in a clone: `codegraph init`. The index is kept fresh by the
  git hooks (§6a) and, in Claude Code, by a post-edit hook; run
  `codegraph sync` by hand after edits made outside those paths.

Commands by intent:

| Intent | Command |
|---|---|
| "How does X work" / feature / bug — **first call** | `codegraph explore "<question>"` |
| Symbol by name | `codegraph query <name>` |
| One symbol's source + callers | `codegraph node <symbol>` |
| Who calls / what it calls | `codegraph callers <sym>` / `codegraph callees <sym>` |
| What breaks if I change it — **always before changing a shared symbol** | `codegraph impact <sym>` |
| Which tests to run for changed files | `git diff --name-only \| codegraph affected --stdin` |
| Directory tree | `codegraph files [path]` |
| Index health | `codegraph status` |

`explore` output is the verbatim on-disk source; do not re-read files it
already showed. Shared symbols that always need `impact` first:
`RagEngine` and the `basilisk.api` DTOs, `run_query`, `generate`,
`QueryOptions`, `QueryResult`, `search`, `hybrid_search`,
`fanout_search`, `per_book_search`, `answer`, `LLMProvider`, `Translator`,
`route`.

---

## 5. Sources of truth (do not rely on memory)

- **What is done / next:** `TODO.md`. Don't redo DONE work.
- **Why things are the way they are:** `ARCHITECTURE.md`. §4 and §5 list
  killed experiments with numbers — **do not retry blindly**:
  HNSW/ANN serving, section breadcrumbs in chunk text, smaller chunks
  (800/120 stays), Argos pivot translation, NLLB-CT2 as primary backend,
  EasyNMT wrapper. Retrying one requires new evidence and the user's OK.
- **Known limits:** `KNOWN_ISSUES.md`. Check whether your task touches one.
- **Retrieval quality:** `evals/golden_qa.json` + `evals/run.py` vs
  `evals/baseline.json` — not intuition, not a single manual query.
- **Library APIs:** the installed version in `uv.lock` / `.venv`, not memory.
  Note the pins: `numpy<2` until a measured, approved upgrade
  (`docs/adr/0003-numpy-pin.md`).
- **Secrets:** `.env` (gitignored) or request-scoped BYOK. Never print them.

---

## 6. Commands

```bash
uv sync                                        # install
uv run python -m unittest discover -s tests    # full suite — must stay green
uv run python -m unittest tests.test_pipeline  # one file
uv run basilisk ask "..." [--jev] [--books srd51] [--provider groq]   # CLI pipeline (= ask.py)
uv run basilisk search "query" --k 5 [--vec]                         # retrieval only, no LLM
uv run python evals/run.py [--quiet]           # $0 retrieval harness vs baseline (SAME/BETTER/REGRESSION)
uv run python scripts/eval_lang_gap.py         # language-gap diagnostics
uv run basilisk ingest data/raw/Book.pdf --source-id book    # PDF -> JSONL
uv run basilisk index data/processed/book.jsonl              # JSONL -> Chroma
uv run basilisk models pull | status                         # fetch / check models
```

Ingest/index rebuild the local index and download models — run them only
when the task needs it and the user approved.

### 6a. Git hooks gate (MANDATORY)

Enable once per clone: `git config core.hooksPath .githooks`.

- `pre-commit` blocks the commit unless every staged `.py` file compiles,
  `ruff check` and `mypy` (strict modules in `pyproject.toml`) pass, and
  the full unittest suite is green. It fails loudly if `uv` is missing
  instead of skipping.
- `post-checkout` / `post-merge` run `codegraph sync -q` (if installed).
- Never bypass with `--no-verify` unless the user explicitly asks.

---

## 7. Code style (from the actual code)

- `from __future__ import annotations` at the top of modules; full type
  hints; `X | None`, `list[dict]`.
- Small pure functions; mark them `Pure.` in the docstring. Docstrings say
  *why* and the measured reason, not a restatement of the code.
- Explicit dependencies, injectable for tests (`QueryOptions` carries
  translator/detector/provider fakes). No hidden globals beyond cached
  loaders; no god modules.
- `log = logging.getLogger(__name__)`; never log key values, only presence.
- Frozen `@dataclass` for options/results.
- Validate at boundaries (`_validate_k`), raise `ValueError` with the value.
- Fallback paths log a warning with the exception **type**, then degrade.
- ~79-char lines, matching the surrounding file.
- Tests: `unittest`, fakes instead of network/model calls; a test must fail
  if the behavior it guards is removed.

---

## 8. Mandatory workflow

Calibrate by size:

- **Substantive task** (retrieval/ranking, translation/language, pipeline,
  Jev gate, prompts, server API, key handling, index format) → apply all
  steps strictly.
- **Trivial task** (typo, one-file local refactor, no contract change) →
  do it directly, still one approved step at a time.

1. **Approval gate.** Never write/edit files or run shell commands that
   change state without the user's explicit approval for that step. Reads
   (list, grep, read, codegraph queries) are always fine.
2. **Clarify first.** Ask which area, what goal, what "done" means. If
   confidence is below ~95% on an ambiguity that changes the design
   (language pairs, book scope, fallback behavior, eval impact), ask.
3. **Scan before acting** with codegraph (§4): `explore` → `callers` →
   `impact` for anything shared. Check the thing doesn't already exist and
   that it isn't a killed experiment (§5).
4. **Plan, then agree.** Write a short plan; implement only after the user
   agrees. Larger features: `prd` → `create-plan` skills.
5. **Incremental execution.** One step at a time; validate each
   (`python -m py_compile`, the affected tests via `codegraph affected`)
   before the next. Never implement a whole plan at once.
6. **Stop on failure.** Test/build/eval errors → REPORT the error, propose a
   fix, REQUEST approval. Never auto-fix in a loop, never silently retry.
7. **No MVP shortcuts that break invariants.** Every fallback path must keep
   working; no stubs left in shipped code; no "temporary" weakening of a guard.
8. **Verify for real.**
   - Always: full unittest suite green.
   - Retrieval changes: `evals/run.py` — zero REGRESSION vs baseline.
   - Language changes: also `scripts/eval_lang_gap.py`.
   - Web changes: a real browser flow (ask → stream → done) against the
     running server, not just unit fixtures.
   - Report only results you actually saw. Never invent a run.
9. **Other people's tests and checks are untouchable.** If your change turns
   an existing test red, assume your code is wrong. Forbidden: editing or
   loosening an assertion, `skip`, deleting a test, adding your case to the
   eval baseline to hide a regression, removing a guard. If you have evidence
   the test encodes a bug — stop and ask the owner.
10. **Does it break someone else's logic?** Before finishing, run
    `codegraph impact` for every changed symbol and state, per consumer,
    that behavior is unchanged or name the change aloud. Narrowing a
    contract (fewer fields, stricter type, new required arg) requires
    checking every caller.
11. **Leave tests behind.** Each substantive task adds tests for what it
    touched. A red test is an investigation, in this order: our code is
    wrong → our change altered unnoticed behavior → the test is outdated by
    an intended contract change → only then the test is bad (with evidence,
    owner's approval).
12. **Keep the record true.** When behavior changes, update `README.md`,
    `TODO.md`, `ARCHITECTURE.md` (decision: context → decision →
    alternatives → impact, with numbers) and `KNOWN_ISSUES.md`.

---

## 9. Never

- ❌ Write/edit/run state-changing commands without approval for that step.
- ❌ Print, log, commit or paste API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`,
  `TYPESAFE_API_KEY`) or put them in chat logs — presence flags only.
- ❌ Commit books, indexes, processed chunks, chat logs or `.env`.
- ❌ Fork the pipeline: the CLI and every consumer go through `basilisk.api`.
- ❌ Add web/HTTP/UI code to the core — it belongs in `basilisk-server` /
  `basilisk-client`.
- ❌ Send the translated query to the Jev gate or the answer prompt.
- ❌ Reintroduce ANN serving, breadcrumbs, smaller chunks, Argos, NLLB-CT2
  primary or EasyNMT without new evidence and the user's OK.
- ❌ Let a translation/detector/intent/gate failure raise to the user.
- ❌ Turn an empty/unknown book filter into "search all".
- ❌ Upgrade numpy to 2.x without the ADR-0003 checklist and the user's OK.
- ❌ Weaken, skip or rewrite an existing test, or edit `evals/baseline.json`,
  to make your change pass.
- ❌ Keep dead code "just in case" (commented-out, `legacy_*`) — delete it;
  git history keeps it.
- ❌ Run `codegraph install` (wires MCP) — this repo uses the CLI only.
- ❌ Push or commit to `main`, or open a PR `development → main` — production
  only receives `release/prod-vX.Y.Z` (cut from `development`) and
  `hotfix/<slug>` via a human-reviewed PR.
- ❌ Push, open PRs, or commit to `development` without being asked.

---

## 10. Checklist before finishing

1. Scanned the area with codegraph before changing it? Nothing duplicated?
2. Not a killed experiment (`ARCHITECTURE.md` §4/§5)? Not redoing DONE work?
3. Invariants (§1) intact: one pipeline, exact serving, width invariance,
   raw query downstream, fail-safe stages, honest empties?
4. `codegraph impact` run for every changed shared symbol; consumers checked?
5. New tests for new behavior; no existing test weakened?
6. Full unittest suite green (actual run)?
7. Retrieval/language change: `evals/run.py` zero REGRESSION (+ lang gap)?
8. Web change: real browser flow verified?
9. No secrets anywhere in code, logs, output or commits?
10. README/TODO/ARCHITECTURE/KNOWN_ISSUES updated if behavior changed?

---

## 11. Branches and PRs

Branching model: `docs/branching.md`. `development` = build and test,
`main` = production. Tasks land in `development` (topic branch
`feature|fix|chore|ci/<slug>` from `development`, or a direct commit when the
user asked for that). Releases: `release/prod-vX.Y.Z` cut from
`development` (version + CHANGELOG) → PR into `main` → tag `vX.Y.Z` on
`main` → back-merge `main → development`. Hotfixes: `hotfix/<slug>` from
`main` → `main`. The `promotion-policy` check rejects other directions.


Branch per feature. PR description: what changed + unittest count + eval
numbers (`evals/run.py` summary) + which docs were updated. Review with the
`code-review` skill before asking a human.

---

## 12. Definition of Done (TZ v2 §7)

**Task** — done only when all hold:

1. The task's own "done when" criterion (TZ v2 roadmap) is met and shown.
2. New tests for the new behaviour; no existing test weakened.
3. The repo's full gate is green in CI (an actual run, not a guess).
4. Retrieval / language change: eval harness 0 REGRESSION (+ language
   slices). Web change: the business-process e2e is green.
5. `codegraph impact` run for changed shared symbols; consumers checked.
6. No secrets in code, logs, output or commits.
7. README / TODO / ARCHITECTURE / KNOWN_ISSUES / ADR updated when
   behaviour changed.
8. Reviewed (`code-review` skill + a human for `main`); the commit or PR
   names the TZ task id (`Task: C5.3`).

**Phase** (Ф0…Ф4) — done when every P0 task is closed and every P1 is
closed or explicitly moved; the three repos are tagged together and
deployed (stage; prod from Ф1); the phase gate metrics are measured and a
go / no-go is recorded; a short retro adjusts the next phase's estimates.

---

## 13. Task tracker — order and closing

Work follows Master ТЗ v2.0 (`docs/tz/` in `GloosaRag/basilisk-server`).
Every task is a GitHub issue titled `[P..M..S..T..] title` with the label
`tz-v2`: server and cross-repo tasks live in `GloosaRag/basilisk-server`,
core-only tasks in `GloosaRag/basilisk-core`, client-only tasks in
`GloosaRag/basilisk-client`. Board: https://github.com/orgs/GloosaRag/projects/1
(fields TZ Status, Phase, Priority, Task ID).

- **Take tasks in order.** The order is the Task ID — phase → module →
  submodule → task (`P00.M01.S01.T01`, `…T02`, … `P12.M03.S02.T03`), not
  the issue number (core and client issues are numbered in their own
  repos). The next task is the lowest open Task ID whose **Зависимости**
  in the issue are all closed and whose phase gate is met; inside a
  submodule the tasks go one by one. Do not skip ahead or start a task
  with an open dependency; preparatory work on stable contracts may run
  in parallel but never closes a downstream task. P12 (real
  staging/production) never starts before P11 is closed. To find it:
  board sorted by Task ID, or
  `gh issue list -R GloosaRag/basilisk-server --label tz-v2 --state open --search "sort:created-asc"`
  (plus the same in basilisk-core / basilisk-client). Moving a task out
  of order needs the owner's recorded decision in the issue.
- **Keep the board card current.** Take a task → `IN_PROGRESS`; done but
  waiting for the owner's confirmation → `REVIEW`; issue closed with
  evidence → `VERIFIED_DONE`; stuck on a missing design or an outside
  decision → `BLOCKED_DESIGN` / `BLOCKED_EXTERNAL` with the reason in an
  issue comment; dropped by an owner decision → `DEFERRED_BY_DECISION`.
  One command (from a basilisk-server checkout; needs `gh` with the
  `project` scope):
  `scripts/tz_status.sh P01.M02.S01.T01 IN_PROGRESS`.
- **Done, tested, evidenced → close.** When a task is implemented, the
  repo's full gate is green and its evidence is written
  (`docs/verification/<TASK_ID>.md`: commit, commands, results, negative
  cases, limits), close its issue with a comment — commit, commands and
  results, link to the evidence — and set TZ Status = `VERIFIED_DONE` on
  the board (`scripts/tz_status.sh <TASK_ID> VERIFIED_DONE`).
- **Not verified → stays open.** A stub, a mock-only test, a plan or a
  skipped check never closes an issue; the comment says what is missing
  and why.
- Name the task ID in the commit (`Task: P01.M02.S01.T01`).
