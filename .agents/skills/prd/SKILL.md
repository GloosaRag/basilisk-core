---
name: prd
description: "Write a Product Requirements Document for a basilisk feature (core engine or a domain adapter) using an 8-section template: summary, contacts, background, objective with measurable key results, segments, value propositions, solution, release. Use when the user asks for a PRD, a feature spec, or to review an existing PRD. Output feeds the `create-plan` skill."
---

# Create a Product Requirements Document (basilisk)

## Purpose

Produce the authoritative spec for $ARGUMENTS. The PRD is the only source of
scope for the `create-plan` skill that follows it, so anything left out here
will not be built, and anything vague here becomes a clarifying question later.

## Before writing

1. Read what already exists — do not re-specify shipped work:
   - `TODO.md` (done steps + next), `ARCHITECTURE.md` (decisions with numbers;
     §4/§5 list killed experiments), `KNOWN_ISSUES.md` (honest limits).
   - Navigate the code area with codegraph CLI: `codegraph explore "<area>"`.
2. If the user gave files, URLs or measurements, read them. Never invent
   numbers: a key result without a baseline is written as "baseline TBD —
   measure with `evals/run.py` first".
3. Think through: what problem, for whom, how success is measured, what
   constraints apply (CPU-only, BYOK keys, fail-safe paths, $0 eval harness).

## Template (8 sections)

1. **Summary** — 2-3 sentences: what this document is about.
2. **Contacts** — name, role, comment for each stakeholder.
3. **Background** — context; why now; what recently became possible.
4. **Objective** — why it matters for the core engine or the adapter.
   **Key results** in SMART form, measurable with the repo's own tools:
   golden_qa PASS/FAIL (`evals/run.py`), recall on a named query, language
   gap (`scripts/eval_lang_gap.py`), latency, unit test count.
5. **Segment(s)** — who uses it (end user asking questions, adapter author,
   maintainer running evals) and their constraints.
6. **Value proposition(s)** — which job it does, which pain it removes.
7. **Solution**
   - 7.1 UX / flows (CLI flags, web UI click-path, API shape)
   - 7.2 Key features — each with acceptance criteria
   - 7.3 Technology (only if relevant; name the module: `ingest`, `index`,
     `retrieve`, `translate`, `decide`, `llm`, `pipeline`; web/API → the
     `basilisk-server` repo)
   - 7.4 Assumptions — what we believe but have not measured
   - 7.5 Fail-safe behavior — what happens when a model, detector, gate or
     provider fails (the raw-query path must keep working)
   - 7.6 Out of scope — explicit list
8. **Release** — first version vs later; relative timeframes, no dates.

## Rules

- Plain language, short sentences. Name concrete files, flags and endpoints.
- Flag every assumption so it can be measured.
- If the feature retries something in `ARCHITECTURE.md` §4/§5, say so and
  state what is different this time — otherwise drop it.
- Save to `docs/prd/prd-<feature-name>.md`.
