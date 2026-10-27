---
name: rules-engine-determinism
description: Implement and verify code-driven D&D 5e game calculations. Use for ability modifiers, dice rolls, proficiency, AC, damage, spell slots, checks, saves and ruleset 2014/2024 compatibility.
---

# Server-authoritative D&D Rules Engine

## Non-negotiable
Language models may narrate and suggest but may not authoritatively decide numeric game state. Server executes typed validated commands. Dice randomness is genuine server RNG; modifiers/state transition logic is deterministic and replayable.

## Development steps
1. Confirm supported ruleset (`5e-2014`, `5e-2024`) and licensed rule sources. No mixing versions silently.
2. Identify canonical character schema, equipment, conditions, features, proficiency, action economy and resources.
3. Define command schema e.g. `RollCheck`, `Attack`, `SpendSpellSlot`, `ApplyDamage`, `Heal`, `ApplyCondition`.
4. Validate preconditions and calculate with pure functions. Inject RNG for testability; use cryptographically secure randomness in production.
5. Record audit events with formula, dice values, modifiers, ruleset, actor, timestamp, action ID.
6. Treat homebrew as explicit scoped ruleset overrides with conflict detection and DM approval.
7. Implement golden cases, boundary tests, resource exhaustion and old/new ruleset matrix.
8. If a mechanic is not modelled, return unsupported/manual ruling, not fabricated values.

## Examples of negative tests
Client submits desired dice result; same slot spent twice concurrently; ability modifier off-by-one; wrong edition; unauthorized player mutates NPC stats.

## Example
"Add server-side spell slot consumption and damage rolls without trusting LLM arithmetic."
