# ARCHITECTURE (shared design notes — committed)

Home for architectural ideas and improvement plans: speed strategy,
Jev integration, and any future structural decisions.
Concrete build steps live in `TODO.md`; user-facing limits in `KNOWN_ISSUES.md`.
Formal decision records live in `docs/adr/` — ADR-0002 domain adapters
(how a domain plugs into the core; ADR-0001, the three-repo split, is in
basilisk-server / basilisk-client).

---

## 1. Speed strategy ("maximally fast RAG")

Measured baseline (cold process, 2026-10-10):

| Segment | Time |
|---|---|
| bge-m3 model load | 17.7s (once per process) |
| Query encode, CPU (live path) | 2906ms |
| Chroma open | 338ms (once per process) |
| Chroma search (top-5) | 32ms |
| Bulk encode 2533 chunks, CPU | ~12 min (once per book) |

Conclusion: Chroma is NOT slow. The bottlenecks are embeddings on CPU
(bulk = one-time cost, query encode = live tax). So the strategy is not
"speed up Chroma" — it is "keep heavy work out of the request path".

Encoder decision (measured 2026-10, `scratch/benchmark_models.py`,
brute-force cosine over 2690 chunks, 5 golden queries):

| Model | Dim | Bulk | Query | Top-1 | Top-5 |
|---|---|---|---|---|---|
| BAAI/bge-m3 (567M) | 1024 | ~12–40 min CPU | 2906ms | 3/5 | 3/5 |
| paraphrase-multilingual-MiniLM-L12-v2 | 384 | 20s | 44ms | 2/5 | 3/5 |
| minishlab/potion-multilingual-128M (static) | 256 | ~0s | ~0ms | 0/5 | 2/5 |
| intfloat/multilingual-e5-small (118M) | 384 | 84s | 189ms | 2/5 | 4/5 |
| intfloat/multilingual-e5-base (278M) | 768 | 114s | 288ms | 2/5 | 5/5 |

Shipped: **multilingual-e5-small** — keeps the flagship grapple top-1,
best recall (4/5 top-5), 15x faster queries, ~10–30x faster rebuilds.
Evaluated and rejected: e5-base (same top-1, 5/5 top-5 — one more query
in reach, but +52% query latency, 2x dims/storage, ~1GB download; the
remaining misses are structural — tables, transliteration — which no
encoder fixes; revisit only on a measured top-1 precision gap).
Killed: potion (no score separation, grapple miss — static embeddings
can't do our UA/code-switched queries); MiniLM (grapple regression:
0.39 flat scores — thinner UA multilinguality); all-MiniLM-L6-v2 and
other EN-only models (excluded untested — UA queries would collapse,
mechanism is certain). e5 needs the `query: ` prefix on the query side
only (`E5_QUERY_PREFIX` in `index.py`) — dropping it costs top-1 hits.
Final hybrid (e5 + BM25 RRF) top-5: original 5 golden queries all PASS
(grapple #0, death #0, rest #0, fireball #3, plate #2); full 27-entry
scoreboard lives in `evals/run.py` output vs `evals/baseline.json`
(current: 17/6/4 — the 6 FAILs are known structural gaps: list recall,
transliteration invisibility, cross-book vocabulary).

Principles (priority order):

1. **Prebuild, never encode the corpus at runtime.** The index is built
   offline (`basilisk index`; books are not in the repo — copyright), never
   during a query. Uploads (`123.pdf`) are indexed as background jobs with a
   progress bar (FastAPI BackgroundTasks / RQ), never blocking a request.
2. **Cheapen the query encode — the only heavy piece of the live path.**
   Done via e5-small (118M, 189ms/query CPU — that WAS the validation the
   old text asked for). Remaining, cheap first: keep the model warm in the
   server process (kills load time); GPU on the server (10–50x, $/month —
   MVP overkill); quantization/ONNX later.
   Target live path: encode (~100ms) + search (32ms) + generation.
3. **Perceived speed > real speed.** Stream the answer over SSE (first token
   in ~1s instead of waiting for the full answer); skeletons/spinners in UI;
   prepare the prompt while searching.
4. **Chroma vs Qdrant is not about speed at our scale.** Thousands of chunks,
   single user: 32ms is noise. Migrate only if scale demands it —
   thousands of books, multi-user writes, vector quantization, replication.
   Serving is exact numpy cosine now, not ANN traversal: on defaults, HNSW
   serving went blind three times (true 0.83-cosine neighbors absent even
   from top-50 while exact numpy ranked them #0; data verified perfect
   first: no NaN, unit norms, stored==fresh). The `hnsw:*` params at
   collection creation are vestigial until ANN returns (revisit when the
   corpus grows 10-50x). Lesson kept: when ANN looks wrong, first compare
   exact vs served ranking; data/code theories only after serving
   is exonerated.
5. **Cache the obvious.** Exact repeats of popular queries
   ("what does long rest give?") → `query → answer` cache for a day.
   Zero encoding, zero LLM, milliseconds. Top-20 D&D questions will cover
   a large share of traffic.

## 2. Jev integration (core innovation bet)

Facts (verified 2026-10-10): Jev (TypeSafe AI, ex-OpenAI RLHF team) is a
hosted discriminative model — zero-shot classification over ≤255
user-defined labels per question, multiple questions per round trip,
typed output (key + per-option probabilities + confidence), ~70–500ms,
~$0.001/decision. Calibration (RLCD) is the selling point, not raw
accuracy (an LLM slightly beat it on raw accuracy in one public test).

Reframe (accepted): Jev picks from FIXED labels — it does NOT extract
open entities. All slots below use taxonomies (sections / intents /
systems), never free-form entity extraction.

### Slots (status 2026-10: A-intent and B-gate shipped, rest pending)

- **A — Pre-router: intent via Jev Choice (`detect_intent()` in `decide.py`).**
  System stays an explicit user choice (`--books`), language stays fasttext
  (11/11, 0.01ms — Jev would be overkill), out_of_scope stays OFF
  (false abstains at 0.68-0.70, no clean threshold). Only the `list_all`
  row changes behavior (k=15 vec-only + list-ALL prompt); everything else
  falls back to today's path. Adaptive `k` and provider pick remain future.
  Risk stands: wrong route = certain failure — low confidence falls back
  to the old path, `--no-intent` kills the whole layer.
- **B — Chunk gate (after retrieval, before LLM, shipped behind `--jev`).**
  N yes/no questions in one round trip: `(query, chunk) relevant?` → smaller
  context → cheaper/faster generation + fewer hallucinations. Measured:
  zero false drops on 7 queries, distractors cut on 4/5 golden. The realistic
  version of "1–2 precise chunks instead of 8–10".
- **C — Answer verifier (after generate).** `(query, context, draft)
  supported?` → low confidence rolls back to "not found". Costs a
  post-generation hop: trust, not speed. Core of the future Medical STRICT.
- **D — Upload classifier (on book upload).** `(filename + first pages) ->
  system?/sourcebook?/language?` auto-tags. One call per document, zero
  runtime risk. Can run parallel to anything.
- **E — Offline eval assistant (outside runtime).** Auto-label hit/miss for
  `golden_qa` runs → scales evals past 5 manual queries. Process
  innovation, zero user risk.

What Jev does NOT give: embedding replacement, guaranteed higher accuracy
than LLM classifiers, offline use (hosted, proprietary, early access —
an overload incident already happened), >255 options per question.

### Structural change: confidence-gated graph

The pipeline stops being linear (`search → answer`). Every Jev node gets
two exits: high confidence → fast path, low confidence → fallback to the
pre-Jev path. Jev never sits on the critical path without a safety net
(System1 intuition with System2 veto). New components (minimal):
`src/basilisk/decide.py` (`gate()`, `detect_intent()`,
`scan_matter_boundaries()`, shared `_call()` with pinned-version fallback),
`DecisionLog` (every decision + confidence + outcome as
JSONL — same visible-artifact philosophy, feeds
threshold tuning and A/B), `--jev` / `--no-intent` flags (one switch back
to baseline each).

### Intent → config → prompt → answer (the core Jev bet)

The categorization drives everything downstream: intent (with confidence)
selects the pipeline config (k, retrieval path, prompt variant), and the
prompt selects the answer shape. Intent is a variable — `detect_intent()`
in `decide.py` is the only producer; downstream (`retrieve`, `answer`)
never knows how the label was made. (No regex stage ever existed — the
earlier "interim regex" plan was skipped straight to Jev Choice, measured
20/30 with the misses documented below.)
Per-intent status (measured 2026-10, probe `scratch/jev_intent_probe.py`):
shipped ONLY the `list_all` row: k=15 vec-only + stronger enumerating
prompt (walks all excerpts, explicit skip-marks; total count still dropped
— small-model ceiling, not a routing bug). The `out_of_scope` row stays
OFF — RU procedural and typo-short queries misrouted to abstain at
0.68-0.70, and no threshold separates cleanly (wrong up to 0.90, right
down to 0.44). `factual`/`procedural` swaps are same-config no-ops.

Intent taxonomy (from measured needs, not armchair):
`list_all | factual | procedural | out_of_scope | chitchat`
(+ `system?`, `language?` in the same Jev round trip, amortizing one call).

Per-intent config (each row measured or explicitly pending measurement):

| intent (high conf) | k | retrieval path | prompt add-on | evidence |
|---|---|---|---|---|
| `list_all` | 12–15 | vec-only | "list ALL matches, don't stop at first" | race eval: vec 6–7/9 vs hyb 3/9 (hybrid HURTS lists — BM25 rewards the rare word in monster lore); generation dropped 6→2 without the prompt |
| `factual` / `procedural` | 5 | hybrid | standard | 5/5 top-5 on golden_qa |
| `out_of_scope` / `chitchat` | 0 | off | abstain, no retrieval, no LLM | saves seconds + full generation cost per hit |
| any (low conf) | 5 | hybrid | standard | = today's path, the universal fallback |

Notes:
- k=15 alone does NOT fix lists (measured: same 2 races) — slots without
  composition (vec-only) and without the list-ALL prompt change nothing.
- Serving is now deterministic (exact numpy cosine in `search()`, HNSW
  traversal dropped after three measured blindness episodes) — so intent
  measurements above are reproducible, not lottery.
- Eval: recall metric (names found / names total, see `scratch/race_eval.py`)
  alongside existing hit/miss; each intent row needs its no-regression proof
  on the other rows before it ships.

### Pilot: passage gate on top-5 (evidence/drop now, conflict later)

Pulled forward from Phase 3 (key arrived early): gate retrieved passages
before generation, one Jev call per passage (gate width follows intent:
20 for lists — recall breadth, 10 otherwise — safety margin over k=5;
explicit --gate-k wins; measured: fireball spell sat at rank ~6-10).
Four Noul questions per
call, adapted from the official RAG-passages cookbook
(docs.typesafe.ai/cookbooks/classifying_rag_passages):
`is_relevant / contains_answer_evidence / contradicts_query_premise /
contains_prompt_injection`, state = {query + passage(id/title/text/meta)}.

- `route()` lives in code with a THRESHOLDS dict (cookbook starting values:
  injection>0.70 exclude; contradicts>0.70 conflict-track;
  relevant<0.45 exclude; evidence>0.55 include; else exclude). Policy =
  constants: re-routing costs zero API calls.
- DecisionLog JSONL (their JsonCache idea = our DecisionLog): every
  decision + confidence + tokens + latency; replay/debug free. Since TZ
  C3.4 it is a port (`basilisk.decisions.DecisionSink`): the library records
  nothing by default, CLIs install `cli_sink()` (query hashed unless
  `--log-queries`), a server binds a per-request sink; a sink failure
  never changes a decision (a read-only data volume used to make every
  gate call fail and silently fall back to ungated hits).
- Wire point: `pipeline.apply_gate()` between retrieval and `answer()`,
  behind `--jev`. Model version pinned (`jev-1.13.0`; 1.12 retired mid-pilot —
  the fallback it forced is why pins exist).
  Parallel fan-out, small pool (rate limits).
- Robustness (C8.1, 2026-10-25). One failing passage used to fail the
  whole `pool.map`, and the fail-safe then sent EVERY passage ungated —
  including any the gate would have dropped as injection. Now: errors are
  isolated per passage (route `error`, excluded); the stage has a 20 s
  deadline, each call a 10 s timeout (was 120 s); at most 8 Jev calls are
  in flight per process; one client per key (hashed) is reused across
  requests; a fallback to the server-default model is routed with the
  pinned thresholds and marked degraded. `gate_status` = off / ok /
  degraded / failed reaches `SearchResult`. Nothing judged -> the
  domain's policy: fail open (D&D, LOOSE — today's behavior) or fail
  closed under STRICT (no passages -> "Not found"). `typesafe-sdk<0.8`.
- Cost: ~20 passages × ~400 tokens ≈ $0.0003/query at the official $0.042/M
  (docs still print $0.42/M in places — a 10x discrepancy to recheck
  on the bill). Measured total gate spend stays in thousandths of a cent.
- Eval (done): golden_qa + 2 negatives before/after — zero false drops,
  distractors cut on 4/5, stays. Conflict block needs false-premise evals
  when its turn comes.
- Deps: `typesafe_sdk` (verify package name at install; fallback: raw POST
  to api.typesafe.ai/v1/systemone). Key: `TYPESAFE_API_KEY` (set).
- Conflict block: explicitly NOT in the pilot. The call already asks
  `contradicts_query_premise`; second iteration adds the separate conflict
  evidence block + "report conflicts" prompt line + false-premise eval
  queries. Deferred, not dropped.

### Phased roadmap (each phase has a kill criterion)

- Phase 0 (done): generate shipped, `golden_qa` baseline measured.
- Phase 1 (shipped, scoped): intent detection only — Jev Choice behind
  `--no-intent` escape hatch; out_of_scope behavior OFF. A/B on `golden_qa`
  + robustness probe (typos/reversed/DE/FR) in `scratch/jev_intent_probe.py`.
- Phase 2: slot D. Zero runtime risk, anytime.
- Phase 3 (shipped): slot B gate behind `--jev`; KILL if no measured gain
  (measured instead: zero false drops, distractors cut on 4/5 — stays).
- Phase 4: slot C, only for Medical STRICT.
- Resolved: early-access key (`TYPESAFE_API_KEY`) obtained mid-project.

## 3. Web architecture — moved out of the core

Decision (2026-10-21): split into three repos (ADR-0001 in `basilisk-server`
`docs/adr/`). Context: the FastAPI + htmx app (`server.py`, `chatlog.py`,
`templates/chat.html`) lived inside the core package, pulling web deps into
every CLI/eval install and coupling UI releases to retrieval releases.
Decision: this repo keeps only the RAG core (ingest → index → retrieve →
gate → answer, behind the `basilisk.api.RagEngine` facade). `basilisk-server`
owns HTTP/SSE, BYOK key handling and the query log, calling the core only
through its `RagCore` adapter → `RagEngine`. `basilisk-client` (React) owns
the UI. Alternatives: keep a monorepo (rejected — web deps + mixed
release cadence). Impact: dropped `fastapi`, `uvicorn`, `jinja2`,
`streamlit` and the `basilisk-server` script from the core; the old
htmx implementation stays in git history (pre-`chore/extract-backend`)
as reference for porting the query/SSE endpoints into `basilisk-server`.

Problem: noisy queries dilute the embedding average and pull wrong
neighborhoods (measured: `правилах/rules` anchor front-matter; lone `3`
matches hundreds of chunks). Clean the query, never the chunks (chunk text
goes to the LLM for humans to read).

- **Baseline: stopwords.** Source: `stopwordsiso` (multilingual UA/RU/EN
  out of the box — better than hand lists). Shipped WITHOUT the planned
  domain tail; instead a minimal keep-list guard (`DomainAdapter.keep_words`,
  `{"long", "full"}` for D&D),
  because the EN list eats the long/short-rest and full/half-plate
  contrasts (measured before wiring). Applied to the query only, before
  both `encode()` and BM25 tokenize; fallback to the raw query if cleaning
  empties it. Harness verdict: neutral (12/3/2, all SAME) — kept on ~zero
  cost/risk, kill criterion stays armed.
- **Stopwords are a domain setting (C6.7, 2026-10-25).** The blind list
  also hit the vector query of every domain: "Is aspirin contraindicated
  before surgery or not?" searched for "aspirin contraindicated surgery
  not?". `DomainAdapter.stopwords` (`StopwordPolicy`): `off` (default for
  new domains), `lexical` (BM25 only), `all` (BM25 + vector query).
  Measured for D&D on the golden set: keeping stopwords in the vector
  query gave SAME 30 / BETTER 3 / REGRESSION 2 (PASS 21 vs 20, but "Які
  раси доступні…" FAILs and "List all races" drops) — so D&D stays `all`.
  Searching every domain (`system=None`) strips a path only if every
  domain does. Gate and answer prompt get the raw query regardless.
- **Known flaw of the layer.** Blind lists cut without context — classic
  `to be or not to be` → empty. Prepositions carrying meaning
  (`під водою`) die alongside junk. So stopwords are a first-line
  heuristic, not the final answer.
- **Replacement: Jev term-judging (needs `jv_live_*` key).**
  Context-aware cleaning via dynamic yes/no questions over the query's own
  words (labels are set at inference time, multi-question per round trip):
  `Привіт! Підкажи, як працює заклинання під водою?` →
  `правила заклинання під водою` (preposition survives — it matters).
  Kill criterion: A/B vs stopwords on the same matrices; no gain → removed,
  stopwords stay.
- **Mandatory diagnostic before any cleaning layer:** the 2×2 matrix
  (language × length) separating the language gap from the length effect —
  so we never fix the wrong disease (length was acquitted this way).

## 4. Killed experiments (why, with numbers — do not retry blindly)

- **HNSW ANN serving (killed 2026-10).** Three measured blindness episodes:
  true 0.83-cosine neighbors absent even from top-50 while exact numpy
  ranked them #0 (vectors/data verified perfect first: no NaN, unit norms,
  stored==fresh). Same code+index served different results across rebuilds;
  query micro-perturbations (`Як` dropped) flipped whole result sets.
  Replaced with exact numpy cosine in `search()` (ms at 5k vectors; Chroma
  kept as store + filter + persistence). Revisit ANN only when the corpus
  grows 10-50x — with the exact-vs-served ritual as the acceptance gate.
  Follow-up (2026-10-25, TZ C5.2-C5.4): Chroma left the query path too.
  Context: every query fetched all filtered vectors from Chroma page by
  page (p50 123 ms / p95 155 ms at 2,643 chunks, linear in size) and BM25
  re-read the book JSONLs; Chroma's only advisories were in its HTTP
  server we never ran. Decision: an index build is a snapshot
  (`vectors.npy` + `chunks.jsonl`) loaded once per process; filters are
  boolean masks; BM25 uses the same rows. Measured: p50 1.7 ms / p95
  4-5 ms at 10k x 384 (synthetic). Builds are written beside the live
  one and activated by an atomic `meta.json` switch; old indexes convert
  without re-encoding (`basilisk index --migrate`, the only `chromadb` use,
  optional extra). Alternatives: keep Chroma as store (slower, a large
  dependency for a key-value file); Qdrant/LanceDB (not needed at this
  scale). Impact: same exact ranking; index format 2.
   Revisit 2026-10-20 (`scratch/ann_probe.py`, 9 queries, same embedding +
   same where both arms): translation fixed the cross-language slice —
   both cleric queries 10/10 overlap, zero blind chunks — but blindness
   persists same-language (grapple 2/10, fireball 4/10, blind chunks absent
   even from ANN top-50). So the disease is not language clusters; suspect
   entry-point sensitivity / small search_ef on defaults / where-filter
   interacting with traversal. Numpy stays; cause investigation pending.
   Cause found 2026-10-20 (`scratch/ann_probe.py --deep`, where x fetch
   matrix): where-filter innocent (nofilter_n50 identical to where_n50);
   n200 fetch rescues everything (grapple 8/8, fireball 6/6) with or
   without where. So the graph reaches the chunks fine — ANN approximate
   ranking just pushes exact-top-10 down to ranks 50-200 on these queries
   and n=50 truncates them. Fix direction if ANN ever returns: over-fetch
   (n~200) + exact rerank top-k, not entry-point tuning.
- **Section breadcrumbs in chunk text (killed 2026-10).** Idea: prefix every
  chunk with its section path (`Races > Dwarf`) so sections travel together.
  Result: net-negative on golden (fireball PASS→FAIL, ua-long hyb 2→0) with
  only narrow wins (en-short hyb 3→5). Mechanisms: (1) two-column pages
  interleave blocks across columns, so nearest-preceding headings misattribute
  (Fireball entry labeled `Fire Shield`); (2) shared prefixes compress the
  similarity margins that precise queries rely on. Code removed entirely
  (git history preserves it); primary objective (list recall)   unmoved.
  Revisit only with column-aware heading assignment, not before.
  2026-10-30 (P02.M01.S02.T02): the section and unit title now travel as
  chunk *metadata* (`section_path`, `unit_type`), never in the text; the
  chunk text is byte-identical, so retrieval cannot move.
- **Smaller chunks (measured 2026-10, kept 800/120).** In-memory A/B over
  identical pipeline (same cleaning/glue/encoder/stopwords/BM25/RRF/depth 50,
  `scratch/chunk_size_experiment.py`): 800/120 → 17/6 PASS/FAIL;
  500/75 → 14/9; 400/60 → 13/10, strictly monotonic decay. Mechanism:
  fragmentation breaks name↔fact co-location that glued 800-char chunks
  preserve (heading separated from `8d6`, price separated from `Латы`).
  Latency side: bulk ~flat (42–46s, batching), per-query ~35ms everywhere
  (one query vector dominates) — the only real win would be ~2x smaller LLM
  context, not worth precision loss on factoids. `parse_pdf` keeps
  `chunk_size`/`chunk_overlap` params for future experiments; prod default
  stays 800/120, no rebuild needed.
- **PyMuPDF `find_tables()` for table structure (measured 2026-10-21, not
  shipped).** SRD 5.1 tables have no ruling lines. `strategy="lines"`
  returns header-only 1-row tables (`Light Armor|Col2|…|Col8`);
  `strategy="text"` cuts words across columns (`Heavy Ar|mor`); 696
  "tables" on 87 pages at 36s per book. The linearized text keeps rows
  contiguous (`Plate 1,500 gp 18 Str 15 Disadvantage 65 lb.`), so the
  structured output would be strictly worse. Revisit only with a layout
  model (e.g. `pymupdf_layout`) and a golden_qa A/B (KNOWN_ISSUES #3).
- **Docling as the default parser (measured 2026-10-30, not adopted;
  `docs/reports/parser-docling-vs-pymupdf.md`).** The layout model asked
  for above, behind the parser port (P02.M01.S02.T01).
  - Probes: table rows, two-column order and stat blocks are kept whole
    by both parsers; PyMuPDF's linearised rows already hold together.
  - Golden scoped pipeline: PASS 25 vs 24, but REGRESSION 4 (grapple uk/en
    FAIL, Fireball and opportunity-attack ranks), from fewer, larger
    chunks (2332 vs 2643).
  - Cost: 236 s and 7.6 GB RSS per SRD vs 9.2 s and 132 MB.
  - Result: PyMuPDF stays the default. Docling is an opt-in parser
    (`--parser docling`, the `docling` extra), for a book where PyMuPDF
    measurably fails, after a golden A/B on that book.
## 5. Query translation fan-out (language gap)

Observed: query language strongly shifts recall (UA `Які підкласи є у жерця`
vs RU `Какие подклассы у жреца` hit different vector neighborhoods).
Mechanism: e5-small cross-lingual UA->RU weaker than RU->RU, and BM25
flat-zeros on cross-script queries (see `hybrid_search()` degrade-to-vec),
so untranslated queries lose both halves.

Shipped: direct MarianMT (Helsinki-NLP `opus-mt-*`: all six ordered pairs
between uk/ru/en, local CPU, no pivot). `LangMap` (`sourcebook->lang` in
`meta.json` + `lang` in chunk metadata, via `fast_langdetect` at index) resolves
`--books` selection to distinct langs; query fan-out translates to each lang,
per-lang `k = width // N` (equal split, `sum(k)==width` so Jev cost never grows),
round-robin merge (reuse `per_book_search()` pattern). Translation ONLY for
retrieval — Jev gate + answer prompt keep the raw query. Fail-safe: model
missing/unusable -> raw query path. Original query kept as one variant (short
queries translate poorly). Models load from the local HF cache only while
`Settings.hf_offline` (default, `BASILISK_HF_OFFLINE=1`); an uncached pair falls
back to the raw query. Correction (2026-10-25): the earlier "auto-download at
index time" never worked — the import-time `HF_HUB_OFFLINE=1` blocked it
(audit CORE-32). Models are fetched explicitly with `basilisk models pull`
(TZ C7.1); `translate_result()` reports `model_unavailable` instead of a
silent raw-text fallback.
Doctrine (2026-10-14): translation is precision, multilingual-e5 is the
recall floor. Chunks stay native-language in one mixed index, so the
encoder must stay multilingual — translation covers only the query side.
A monolingual encoder would need the corpus translated per language
(or per-language indexes) and would zero-out every uncovered pair
(e.g. tomorrow's German book); multilingual degrades gracefully instead.
Revisit only if the corpus ever becomes monolingual.
Measured 2026-10-14: UA cleric-subclass query `Які підкласи у жерця` ->
`Какие подклассы у жреца` (correct game terms); fan-out recall UA 0/4 -> 4/4
(p.105 #2 + p.107 #4, all needles; round-robin en/ru split visible).
Killed: Argos Translate (pivot uk->en->ru produced garbage on
short queries: `подклассы->рецепты`, `жерця->алтаре`; direct uk<->ru packs
don't exist in its index at all — do not retry).
Killed: NLLB-200-distilled-600M + CT2-int8 as primary backend (measured
2026-10-14: `жерця->жертве`, `races->гонки` on domain terms; 599MB + ~250ms,
no better than bilingual MarianMT — demolished, incl. `ct2-models/`).
Future: user-declared primary language (frontend setting) drives the pair
matrix as (user_lang <-> book_lang) instead of today's fixed uk/ru/en
query set — same Translator interface, LangMap already provides the
book side, map entries stay convention-based
(`Helsinki-NLP/opus-mt-{src}-{tgt}`).
Mental model (librarian): per query look at (prompt_lang, book_langs) —
know both -> translate; model missing but existing -> download once to the
HF shelf, reuse forever; language unknown entirely -> search raw, never
break. Server startup pre-warms the shelf from LangMap (`basilisk-server`)
so the first query never stalls mid-request on a fresh machine.

Term carry-through (2026-10-21, `carry_terms`). MarianMT paraphrases
rule terms (`захоплення (grapple)` -> `capture`), which dropped the SRD
Grappling page from a UA query's top-5. Words the user already wrote in
the book's script are appended to the translation (same-script pairs such
as uk->ru carry nothing, so the RU path is untouched). Width invariance and
the raw-query rule for gate/prompt are unchanged. Golden fanout verdicts
unchanged (no golden query carries such a hint); live check: Grappling
p.94 back in top-3. Remaining gap without a hint -> per-adapter glossary
(KNOWN_ISSUES #12).

Translation service (C7.3, 2026-10-25). Warm MarianMT on CPU (Apple M,
10 cores) cost p50 286 / p95 800 ms per query: opus-mt ships `num_beams=6`
and latency is linear in output tokens (27-word query: 41 tokens in, 44
out). Five uk queries (5-27 words) x uk->ru/en, result cache cleared:

| beams | weights | p50 ms | p95 ms | golden set (pipeline/scoped) |
|---|---|---|---|---|
| 6 (model) | fp32 | 286 | 800 | SAME 34 BETTER 1 REGRESSION 0 |
| 1 | fp32 | 179 | 478 | SAME 33 BETTER 2 REGRESSION 0 |
| 6 | int8 | 196 | 527 | SAME 34 BETTER 1 REGRESSION 0 |
| **1** | **int8** | **132** | **341** | **SAME 33 BETTER 2 REGRESSION 0** |
| 1 + 6 threads | int8 | 118 | 300 | same translations |

Decision: greedy decoding by default; dynamic int8 (`torch.ao`
quantize_dynamic on Linear) is opt-in (`BASILISK_TRANSLATE_INT8=1`). int8
first shipped as default too, but its translations depend on the CPU's
quantized engine: identical golden verdicts on Apple M (qnnpack), while
the Linux x86 CI eval (fbgemm) moved "Чому long rest відновлює всі хіти…"
down a rank (REGRESSION 1, still PASS) — production runs on x86, so the
default stays fp32. `BASILISK_TRANSLATE_BEAMS=0` restores the model's own
6 beams. Threads: 1 -> p95 527, 2 -> 370, 4 -> 325,
6 -> 290-300, 8 (torch default) -> 341: the efficiency cores slow it, so
`BASILISK_TORCH_THREADS` = performance cores is a deployment setting, not a
code default. The criterion (p95 <= 300 ms, <= 30 words, warm) holds with
int8 + 6 threads on this machine; the fp32 default measures p95 478 ms
(411 ms at 4 threads) — int8 needs its own x86 golden run before it can
become the default again. Also: an LRU of 1024 translations (regenerate
and retries translate once), single-flight loads, a 60 s negative cache
for loads that failed slowly (a fast offline cache miss retries at once,
so `models pull` is picked up), a 2 s budget for all fan-out translations
of a request (later targets search with the raw query), output capped at
2 x input + 16 tokens (the model's 512 let a repeat loop run for seconds),
inputs over 128 tokens cut with a warning (lengths only, never text), and
`translate.service_status()` for diagnostics.

Alternative (documented, not installed): CTranslate2 int8 serving of the same
OPUS-MT weights for lower latency.
Engine `ctranslate2>=4.1.0` (4.8.3 verified, macOS ARM64 wheels, Apple
Accelerate, CPU-only on Mac — no mps backend), `compute_type="int8"` +
`translate_batch(beam_size=1)` ≈ 10-20ms/short-query (to be measured).
Models: `opus-mt-uk-en/en-uk/uk-ru/ru-uk` ~75MB int8 each; `opus-mt-ru-en/en-ru`
~200MB int8 each; all six ≈ 700MB-1GB. Install: `pip install
"ctranslate2>=4.1.0" transformers tokenizers sentencepiece huggingface_hub`,
one-time online convert `ct2-transformers-converter --model
Helsinki-NLP/opus-mt-XX --output_dir ./ct2-models/XX --quantization int8`,
then offline via `HF_HUB_OFFLINE=1 + local_files_only=True`. `faster-translate
1.0.2` skipped (Bengali-only) — use raw ctranslate2+transformers singleton.
Details: `.tmp/external-context/ctranslate2/`,
`.tmp/external-context/helsinki-nlp/`. Revisit when translation exceeds ~5% of
p95 latency under concurrent load, or short-query quality complaints persist —
35ms saved is ~1% of a 3-7s RAG pipeline today, while +1GB image/RAM is paid
on every deploy (see web-architecture cost reasoning).

## 6. Explicit rulesets (P02.M03.S01.T01)

Context: an adapter supports a domain, not necessarily one edition of every
book in it. A source name or language cannot prove its rules edition.

Decision: an optional frozen `RulesetRef` names system, edition,
content_revision and rules_pack_version separately. Ingestion accepts only
explicit source values; unknown stays None. Rules queries require a selected
edition. Before language planning and ranking, retrieval derives an immutable
view of the pinned exact-store build. Vector and BM25 use that same view;
the lexical cache adds the selection to its key. Notebook and source masks
still apply normally. Empty selected evidence refuses without an LLM call.

Alternative rejected: filtering only the top-k hits or only sourcebook names.
Another edition could occupy every slot, and one source id can contain rows
with different editions. The mixed-edition top-1 fixture proves pre-filtering
recovers the eligible row even when the forbidden row ranks higher.

Impact: additive API/CLI options, independent citation/document provenance,
and re-indexing when explicit ruleset metadata changes on a re-upload. General
retrieval and existing indexes retain their prior behavior. Comparison is an
explicit retrieval permission, not the later structured comparison-answer
feature. No D&D edition enum is hard-coded into the domain-agnostic core.

## 7. Explicit document parser contract (P02.M02.S01.T01)

Context: PDF ingestion is measured and must remain unchanged, while new
formats need structural locators without fabricated PDF pages.

Decision: `basilisk.api.parse_document` dispatches explicit-format bytes to
PDF/DOCX/HTML/TXT/MD adapters returning the same immutable ParsedDocument.
Blocks identify exact slices of its text and carry section paths, real page
geometry when applicable, or line/element locators otherwise. PDF extraction
reuses the existing cleaning, layout and domain-unit helpers. The proven PDF
ingest/chunk path remains the default; new formats are explicitly opted into
through core IngestRequest.format.

Pageless ingest splits blocks with inherited structure and preserves offsets
against the parsed text. Index rows keep null page/page_label/bbox values;
the shared prompt/citation resolver uses `[source, lines.start-end]` for both
ordinary and streamed answers. Parser/format/chunker versions participate in
re-upload idempotency. No second document registry or retrieval pipeline is
introduced.

Safety: no URL fetching, ZIP extraction, external XML entities or execution
of active markup. Source/expanded bytes, text, blocks, XML nodes and markup
depth/events are bounded; cancellation is checked during parsing. Complex
structure is kept or explicitly reported as lossy. Process-level isolation
and HTTP MIME/capability integration remain backend responsibilities (T02).

Verification: fresh SRD 5.1 ingestion produced a byte-identical 2643-row JSONL
after this change; the existing PDF index and retrieval baseline were not
modified. New-format tests use real in-memory documents and exercise the
same facade, index and citation pipeline.

### P02.M03.S01.T02 — Versioned domain terminology

Context: general MT paraphrases domain names, and script-based carry_terms
cannot recover a canonical name the user never supplied. Decision: immutable
Glossary/GlossaryTerm values belong to DomainAdapter. Longest, whole-phrase
matching protects separate named entities; MT sees only surrounding prose,
then target labels are restored. Lexical expansion appends canonical labels
without modifying corpus text, vectors, raw gate input or answer questions.
The standard service's translation cache includes glossary version and a
content fingerprint; BM25 corpus caches remain independent of query aliases.
Explicit injected Translators retain their existing terminology ownership.

An automatic synonym model was rejected: it can conflate specific spells.
The adapter seed is four concepts, not a claim of complete reviewed terms.
TermInfo provides vocabulary and source references without generating rules.
Existing downstream consumers get optional DomainInfo metadata; corpus calls
retain their authorization scope. Budget and cancellation checks apply between
MT segments. Measured SRD golden: PASS25/FAIL14, SAME36/BETTER3/REGRESSION0
(previous PASS24/FAIL15, SAME37/BETTER2/REGRESSION0), baseline unchanged.

### P02.M03.S01.T03 — Scoped authority of verified evidence

Context: semantic retrieval order cannot establish authority. An uploaded note
is untrusted content; approval, scope and applicable exceptions are separate
facts. Decision: an immutable AuthorityRequest/AuthorityClaim policy plus the
explicit RagEngine.resolve_authority facade. General search/ask keep their
document-RAG behavior. Backend-owned confirmation records enter through a
trusted Ports.authority_provider, never request fields or book prose.

Edition, scope and target_rule match before ranking. Confirmed overrides
outrank applicable specific exceptions/errata, then general base rules;
explicit numeric priority breaks ties within a level. No supplement-wide
penalty exists. Canonical rule_value is caller-owned semantic metadata, not
text equality or a generated guess. Equal top ranks with incompatible values
yield CONFLICT with every contender; absent applicability/value or an omitted
as_of for validity metadata yields UNKNOWN. Period endpoints are inclusive;
dates never establish priority and no wall clock is inferred.

The facade confines library/notebook scope and workspace, pins one index
build and checks every referenced chunk's ruleset, source id and exact source
version inside AuthorizedCorpus before applying the policy. Missing or stale
claims grant no authority. Both confirmed contenders survive a conflict;
an evidence budget that cannot hold all of them yields UNKNOWN, not truncation.
Provider failure yields UNKNOWN; store failure has typed/sanitized errors;
cancellation/deadline take precedence over either failure. Claims are bounded
(512); no authority result cache is introduced. Returned fingerprints bind
policy, request/date, confirmation/source versions, corpus and build so a
future backend cache can invalidate approvals without sharing across tenants.

Alternatives rejected: trusting a self-declared source kind in upload metadata,
sorting all books by a universal publication hierarchy, comparing prose hashes
as semantic contradictions, or allowing an LLM to pick a tied override. P06
still owns approval authenticity/lifecycle, semantic extraction, cross-corpus
orchestration and the final action verdict. This core method resolves evidence
precedence; it does not execute rule effects or assert a game action is legal.

Actual synthetic document ingest/index/facade verification selected the base
over an unconfirmed hostile note, selected a confirmed override, and retained
both conflicting override evidence sets with CONFLICT. Existing scoped/all
golden remained PASS25/FAIL14, SAME36/BETTER3/REGRESSION0, baseline unchanged.

### P02.M03.S02.T01 — Suspicion as a signal, not a capability

Context: the paid Jev gate is optional, and prompt wording alone cannot
establish trust in uploaded text. Decision: a pure bounded local heuristic
emits versioned fixed reason codes for instruction override, secret requests,
role spoofing, external commands and state writes. It normalizes only its
matching copy (NFKC/casefold/format controls); source text/offsets are intact.
The 128,000-character bound flags oversize input rather than accepting an
unchecked tail. No model/provider/tool/credential dependency is introduced.

Ingest records signals on each chunk. Whole PDF-page and pageless-block
inheritance prevents chunk boundaries from losing a directive; conservative
neighbor false positives are explicit. Index metadata preserves these reasons
and checks text again. Query-time scanning covers old rows and prompt-rendered
provenance; forged/stale unflagged metadata cannot suppress detection. Stored
suspicion only adds exclusion. No index schema bump, content rewrite, vector
rebuild, cache or migration is required; old manifests stay readable.

STRICT removes flagged candidates before the optional judge and after its
output, before ordinary/streamed generation and briefing. The low-level
answer/prompt helpers enforce the same policy. Empty evidence uses the fixed
refusal without a generation call. LOOSE/STANDARD retain their current data
flow. Separate review DTOs expose typed signals/source versions while existing
search/ask Hit wire fields stay unchanged; raw queries, exact
ranking and fan-out widths are unchanged. STRICT authority excludes a whole
confirmed claim if any referenced evidence chunk is suspicious; confirmation
does not bypass quarantine. LOOSE authority precedence is unchanged.

False-positive inspection is a separate RagEngine method. A trusted Ports
callback must authenticate current owner/workspace membership; a normal corpus
grant, a truthy non-bool, document prose or a request flag cannot unlock it.
Source grants narrow the notebook, output is capped by budget.max_k and
continuations bind the pinned build. Changed builds require a restart.
Cancellation and sanitized typed failures apply. Review has no mutations,
clearance, policy override or capabilities. Backend HTTP/UI and approval
lifecycle are outside this core task; server files/pins are not changed.

Alternatives rejected: automatic deletion of flagged source text, calling
unflagged input safe, relying on an extra paid classifier for every upload,
or a public allow_suspicious switch. Finite heuristics can miss attacks and
flag educational quotes; no classifier accuracy claim or complete prompt
injection defense is made. Documents never receive tool, network, Canon or
credit-writing capabilities under any grounding policy.

Independent review found and fixed unbounded Cyrillic-regex suffixes and
role whitespace that could cause excessive CPU work. All ambiguous spans
are bounded; a subprocess deadline regression covers maximum-size repeated
Cyrillic and whitespace inputs. Final reviewer probe on 128,000 characters
took 0.320/0.353/0.076/0.018 seconds for the four adverse cases. Synthetic
PDFs with the cached real E5 encoder verified hostile/false-positive refusal
and separate owner inspection; clean evidence produced valid citations.

### P02.M03.S02.T02 — Immutable public publications, private tenant identities

Context: a library/notebook filter alone does not record public rights, and
two tenants using the same notebook id must not share a private content-hash
receipt. Decision: PublicCorpusSpec/PublicLicense record publisher-verified
exact bytes, rules edition, attribution, rights evidence and explicit
redistribution permission. Publication has a separate trusted authorizer,
default deny, and requires a library scope. An upload cannot promote itself.

The immutable public:name:version namespace has a deterministic opaque source
id. Index writes reject a changed source hash/license/parser configuration
under that identity, even inside the writer lock. A new version is a new
source, including when bytes match. Private dedup does not join public
namespaces. Public metadata is preserved in rows, document entries and an
optional public_corpora manifest catalogue, present only for published content
so legacy manifest keys keep their contract. Public entries survive private
add/delete and full-index carry-over; ordinary document deletion cannot
remove them. No public content deletion/withdrawal API is introduced here.

New private document ids and content dedup include workspace + notebook.
Manifest and row ownership are explicit. A ContextVar workspace read scope
selects an ExactStore view before dense ranking, lexical pool construction
and language/source planning; BM25 selection keys include workspace. Scoped
facade reads (authority, screening review, briefing) use the same view.
Nested/concurrent calls do not mutate global settings or the base store.
Existing search/ask/stream DTOs and core context wire fields are unchanged.

Compatibility: the trusted local operator retains legacy library access and
the existing golden corpus. Nonlocal public callers see only explicitly
published versions; deployments must publish reviewed rights before upgrading
their pin. Old private rows keep the existing globally authorized notebook
model, with no inferred tenant assignment. New tenant rows additionally
require exact workspace membership. No source files, baseline or live corpus
are migrated. Backend authentication, publisher routes/UI and release pinning
remain separate work, while the core enforces its supplied grant and rights
metadata. Actual source/member revocation races are the next task T03.

Source grants also bound list/delete/ingest, not just query filters. Review
found that cancellation during encoding could otherwise publish an immutable
version. Shared writer checks now run after encode, after lock acquisition,
after staging and just before atomic manifest replacement. A canceled writer
cannot activate its staged publication; the existing live manifest stays
unchanged. Tests exercise each of these boundaries with real temporary builds.

Alternatives rejected: cross-tenant hash deduplication, treating every existing
library file as licensed, an upload-controlled public flag, in-place mutation
of a published revision, or per-request mutation of process settings. The
namespace is a logical immutable publication inside atomic index snapshots;
shared public bytes are deliberate, private source identity/ACL is separate.

### P02.M03.S02.T03 — Revocation epochs and final disclosure checks

Context: a build may finish after deletion, and a stream may hold older hits
while membership changes. Decision: a durable source-access.json holds scoped
monotonic revocation cutoffs, separate from legacy index-manifest wire keys.
Its keys hash workspace/notebook/source identity; no source text or credentials
are stored. Deletion writes the cutoff under the same interprocess writer lock
before removing rows, including a first upload with no entry yet. Failure of
the later build does not make hidden data readable. Corrupt access state fails
closed. Future explicit writes use the new epoch; old queued work retains its
old lease and cannot refresh itself.
Legacy rows retain their actual storage workspace in derivative leases.
Existing legacy revoke/delete resolve that stored key under the writer lock;
an unknown pending notebook source invalidates both current and legacy keys
in the same registry write. Tenant ingestion never deduplicates against a
readable legacy source. Live ACL source batches are bounded to512 without
restricting an otherwise authorized larger source selection or document list.

SourceLease binds source id/hash, scope fingerprint, revision and purpose.
prepare_ingest captures it before queueing; ingest requires it for trace.job_id
calls plus a live AccessRequest authorizer. Synchronous calls capture before
parsing. The shared writer validates revision before/after encoding, under
lock and at atomic manifest replacement. Its per-operation callback rechecks
current service ACLs at that final boundary. Guard context is bound only for
the commit, so a separate nested operation during encoding cannot borrow the
outer write's guard. No new row is READY through core when its lease is stale.
Public publication uses prepare_publication and the same mandatory saved-lease
rule for job_id calls; an old public retry cannot restore a withdrawn namespace.

Rows and document entries carry their access revision. A read-only live view
removes revoked evidence before exact ranking, source/language planning and
BM25 construction; cache identity includes the access-state revision. Explicit
revoke_source requires a live service grant, hides private/public sources and
clears loaded store/lexical caches. Immutable public content/rights are retained;
withdrawal changes availability. Restoring the same approved bytes through a
fresh publication does not revalidate an older derivative lease.

The live service authorizer is never cached. Retrieval and generation check
before context dispatch and disclosure; ask rechecks after the provider;
stream checks metadata, dispatch, each token/citation and done and closes the
provider iterator on denial. Briefing and owner review also recheck before
returning text. Already released data cannot be recalled. The caller supplies
current principal/role decisions; synchronous legacy scope remains trusted,
while queued jobs without a live callback fail closed.

prepare_derivative/validate_derivative bind future export work to current
version/epoch and read/export permissions. lookup_citation requires source id,
chunk id, exact version and authorized context; it filters the live scope
before considering a raw id and preserves STRICT quarantine. No global raw-id
resolver or source-result cache is introduced. Existing API result/context
wire fields remain unchanged; lease arguments and DTOs are separate additions.

Alternatives rejected: deleting only vector pointers, trusting a queued old
scope indefinitely, refreshing leases automatically on retry, caching an allow
result, or holding writer locks during model work/streaming. A core filesystem
commit is not a transaction with a backend DB/object store: consumers must wire
current ACL callbacks, saved job leases and their own final READY/export check
before pin upgrade. No backend source/worker/UI change is included here.
Historical-build erasure/retention and hard interruption of native computation
remain separate concerns; revoked outputs are refused even if computation ends.

### P03.M01.S01.T01 — Conjunctive evidence filters (preparation)

Context: workspace/source and RulesetRef filtering exist, while visibility,
exact source versions and explicit applicability dates need the same serving
boundary. Decision: immutable EvidenceFilter/SourceVersion values; trusted
service policy AND request narrowing, never an override. Empty selections
match nothing. Unknown visibility/version cannot satisfy an explicit filter.
Optional domain dates have inclusive bounds, with no wall-clock default;
malformed/reversed intervals fail closed. Domain dates do not establish a
universal authority hierarchy.

A request-local filter scope selects one ExactStore view before dense search,
lexical pool construction and fan-out language/source planning. Cache keys
include canonical filter fingerprints; nested scopes only add constraints.
The shared pipeline reapplies filters after the passage stage and at generation.
Explicit ruleset filtering is also reapplied after the stage. Existing scoped
source/content_only flags remain intact. An empty constrained context refuses
without generation for ordinary and streamed calls.

Stage outputs are restricted to a deep canonical snapshot of the input pool,
binding chunk id, text and full metadata, independent of score/order. The stage
cannot inject another source or mutate an input in place to author evidence.
Tenant/notebook/source/content_only constraints run before and after it; final
disclosure validates hit-derived source ids as well as requested grants.

All other source-read facades bind the trusted policy scope; metadata-only
catalogues use the same matching facts. Live disclosure checks refresh policy,
so a narrowed current policy discards an already-computed answer. Context and
result DTO wire fields stay unchanged. Search/Ask request options are optional;
no backend routes/OpenAPI or release pin is changed here.

SourceMetadata is supplied by a trusted per-source service port, not document
text or an upload policy flag. Metadata persists in rows/document entries.
Private changes require explicit revoke and fresh ingestion/lease: old results
are invalidated instead of silently retaining a stale visibility label. Public
metadata remains immutable under a publication identity. Missing provider keeps
known metadata; provider failure/untyped output never becomes unrestricted.
The metadata comparison is independent of domain/parser selection and is
repeated under the writer lock. Two first ingests with conflicting facts at
one epoch cannot overwrite each other. A fresh explicit revocation is required.

Alternatives rejected: post-ranking-only filtering, trusting model reranking
to respect ACLs, a request field that replaces service policy, date inference
from filenames/languages, or reusing broader BM25 pools. The later rerank stage
must share the final post-stage boundary; no new ranking model is shipped by
this task. This is preparatory implementation allowed on stable core contracts;
P02.GATE still depends on backend tasks and is not declared passed here.

### P03.M01.S01.T02 — PassageGate port (preparation)

Context: existing Jev implements calibrated routes, per-passage errors and a
20-second stage deadline. Alternative selectors need the same fail-safe and
authorization boundary without moving intent/domain policy into retrieval.
Decision: PassageGate.judge receives raw query and copied authorized candidates;
GateCapabilities distinguishes semantic verification from relevance selection.
JevPassageGate delegates to existing decide.gate/kept/status with unchanged
thresholds, model and records. Legacy callbacks are wrapped; an explicit port
takes precedence. NoOp reports off; explicit scorer/threshold selection reports
degraded, never verification success. Neither satisfies an enabled STRICT gate.

GatePolicy controls timeout (default20s, finite, at most120s) and optional trusted
require_verification. The latter cannot be disabled in a request and refuses
even for LOOSE generation when missing/off/failed. Existing optional gate-off
behavior stays off; mandatory local STRICT screening remains independent.
STANDARD failures preserve original pre-stage evidence, STRICT enabled gate
failures refuse. Intent vocabulary stays in DomainAdapter.

Adapters run with copied ContextVars and isolated hit copies in at most four
worker slots without a pending queue. Parent cancellation propagates instead
of becoming a fallback; child stage timeout degrades. Timed-out work retains
capacity until completion, so repeated outages do not create unlimited workers.
Late results/mutations are discarded; the canonical post-stage boundary still
checks evidence identity/scope. Hard cancellation of native work is not claimed.
Jev registers its inner provider futures in that permit group, so its existing
shutdown(wait=False) cannot free capacity while descendants still run. Four
retained groups bound default inner worker pools to16; existing _JEV_SLOTS also
limits actual client calls to8. The inner deadline leaves min50ms/20% for partial
record assembly before the outer watchdog. Fast judged passages survive a
partial timeout; timed-out passages retain error records and are excluded.
Direct decide.gate callers outside a port group keep the existing deadline.

Alternatives rejected: treating a no-op as verified, interpreting arbitrary
vector/BM25 scores on one default scale, unbounded background timeout threads,
or weakening local screening when Jev is unavailable. Existing response/context
wire contracts and backend pin stay unchanged. This is stable-contract core
preparation; downstream issue closure still requires the phase/order decision.

### P03.M01.S01.T03 — Conflict evidence and fanout invariants (preparation)

Context: Jev already routes contradictions before relevance/evidence, but
kept() intentionally includes only include records. Conflict text was silently
dropped before generation, hiding evidence useful to correct a false premise.
Decision: leave calibrated decide.route/kept unchanged, retain conflict records
at the shared pipeline boundary after canonical identity, corpus, edition,
visibility/date/version and STRICT screening checks. Retrieval.hits contains
the union for existing response/citation/ACL consumers; internal conflicts
references the canonical subset, without a new API result/context field.

The prompt renders ordinary and conflicting excerpts as separate data blocks,
with the original neutralized text and source markers. Trusted instructions
distinguish false question premises from source disagreement and require
attribution/citations for each present side, without assigning authority.
No active gate means no invented conflict annotation. Negative/raw queries
remain untouched by downstream gate/generation; translation is retrieval-only.
No changes to split_width, refill, round-robin or exact/BM25 RRF algorithms.

One pack_context implementation alternates tracks under a token budget while
preserving order within each, whole passages and conservative header cost.
Generation, citation resolvers, diagnostics and live disclosure use that same
packed set. Dropped evidence yields an explicit incomplete-comparison note;
an empty conflict context refuses without generation. With no conflicts the
existing prompt/budget behavior is unchanged. No hidden source or extra passage
can be introduced by a conflict argument/record.

Alternatives rejected: treating conflict as irrelevance, an unscoped side
channel, silently truncating a minority track, inferring authority from a
judge label, or claiming hosted answer quality from local fixture generation.
Global phase/dependency acceptance remains open; this is core preparation.

### 2026-10-31 — Owner-approved core-only ordering

After reviewing ready #18, the owner explicitly authorized closing verified
P03 core tasks before global P02.GATE while backend stays outside this work:
«Да, закрывать готовые core по порядку». The decision is recorded in core
issues18–20 as required by AGENTS.md §13. It supersedes the preparatory/pending
closure status above for these verified tasks and permits the next P03 core
tasks to continue in order. It does not close backend work, declare P02.GATE
passed or authorize production promotion. Each core task still needs actual
tests, evals, independent review and evidence; the existing Actions-billing
local-gate exception remains separately recorded.

### P03.M01.S02.T01 — Measured opt-in reranking

Context: exact/RRF ranking is the stable baseline. A CrossEncoder may improve
ordering but consumes per-pair CPU, tokens and model memory. Decision: a
RerankProvider receives bounded immutable text pairs after corpus/evidence/
STRICT filtering and returns scores only. Stable sorting reorders the canonical
prefix, never source text/ids/metadata; ties/tail retain order. Existing candidate
width/fanout/gate budgets stay unchanged. Rerank failure preserves the original
ranking and marks diagnostics; parent cancellation stays typed. No result/
context wire field or backend pin changes. The stage is off unless a trusted
service explicitly supplies the provider.
The facade installs a live evidence guard around dispatch/result so access
loss during retrieval/scoring stops before the next provider/gate. Access
errors propagate outside optional-stage fallback. Source text IPC uses UTF-8,
avoiding artificial ASCII-escape inflation for Cyrillic inputs.

One bounded adapter slot/no queue limits late native work. RerankPolicy caps
N, pair/total tokens, time and model RSS. CrossEncoderReranker runs a reviewed
local safetensors snapshot on CPU in a disposable POSIX process group, with
remote code/network disabled and no BYOK environment. Tokenizer truncation/
counting enforces512 pair/8192 total defaults; private unlinked IPC has input/
output size limits. A20ms parent RSS watchdog includes descendants and kills
the owned group on excess/timeout/cancellation, then reaps it. Final child peak
RSS is also checked. Sampling may temporarily overshoot; strict deployment
allocation ceilings remain an OS/container boundary, not a Python promise.

Measured candidate mMARCO@1427fd652930e4ba29e8149678df786c240d8825: 33 eligible
golden entries, shared scoped hybrid top20, rerank first16, metrics@5. Needle
recall0.5421→0.6162; candidate-conditioned nDCG0.4151→0.5042. Total p95 increases
1.043s→8.318s; extra child peak1,031,127,040bytes; hosted provider charges$0.
Eight entries have empty candidates under existing corpus scope,25 run model
inference. These are a measured retrieval slice, not universal answer quality.
Model stays off by default because of added latency/RAM. No baseline is edited.

Alternatives rejected: silently enabling a model from generic benchmark claims,
unbounded persistent model caches, a thread-only memory timeout, score-scale
mixing, changing corpus filters during ranking, or sending private text to a
hosted scorer by default. Cold process/load costs are included honestly; future
warm-worker optimization needs its own bounded lifecycle and measurements.

### P03.M01.S02.T02 — Finite query plans with shared budget

Context: related-rule/compare questions may need several retrieval questions,
but an unrestricted LLM loop could expand scope or spend a fresh budget on
every retry. Decision: a separate prepare_decomposition/search_decomposed
facade orchestrates the existing _retrieve/shared pipeline. Ordinary search/
ask stays unchanged. Text-only SubqueryPlan forbids URLs, overrides, tools and
nested plans; duplicates are removed. The trusted planner runs once, bounded
by time, query characters and declared token budget; no default hosted planner.
No planner means one original question.

One total candidate allowance is min(policy limit, caller max_k), split across
all questions. Each inherits corpus/workspace, sources, ruleset, evidence
filters/content_only; k/gate width and child context are capped to its share.
One absolute deadline covers planning/steps and does not restart on replay.
Results retain separate raw subqueries, SearchResults and static error codes;
execution status does not establish source authority or answer truth.

Caller-held DecompositionState binds its engine owner, request/scope/budget/
policy, gate/verifier capabilities and current domain grounding/prompt policies
plus the index/access/evidence-policy fingerprint. Moving a handle to another
engine is rejected, including one with stricter verification requirements.
A lock rejects concurrent reuse. Reservations
are made before each attempt; successes and failures are terminal. Same-state
retry skips attempted slots, returns deep-copied results, and never re-plans or
reserves twice. Parent cancellation propagates; a failed/interrupted step cannot
silently rerun. Cached evidence is reauthorized, and snapshot/scope changes
reject the handle before disclosure. No keys are stored or printed by repr.

Alternatives rejected: an agent loop, planner-supplied source grants/URLs,
fresh per-step max_k/deadlines, a global private-result cache or pretending an
in-memory handle is durable across workers. The consuming service must own any
durable atomic job ledger. A fresh handle is an explicit new operation/budget;
core adds no DB/HTTP dependency. Strict invalidation on any index change is
conservative but avoids serving stale editions/versions after replay.

### P03.M01.S02.T03 — Explicit edition/version comparison sets

Context: a broad compare_editions flag exposes known editions but does not
identify two selected publication versions or preserve their evidence groups.
Decision: separate RulesetComparisonRequest with two distinct RulesetTargets,
each a known-edition RulesetRef plus optional exact source-version selection.
Both target one registered system; no edition inference or source grant in a
model output. Each target narrows parent evidence filters, then runs the same
_retrieve pipeline with exact edition/revision and compare_editions=False.

The finite two-search operation shares min(policy candidate limit, caller
max_k) and one absolute deadline. It invokes no query planner or agent loop.
Requests preserve raw query, authorized corpus/sources/content_only and trusted
policy. Final raw evidence is reauthorized; index/access/evidence/execution
policy changes abort disclosure. Existing ordinary ask remains unchanged.

Output has separate left/right SearchResults, requested target versions and
actual chunk/source/version/RulesetRef locators for citation lookup and UI
labels. Matching rule names or source ids never collapse across the two sets.
Unknown source byte versions are incomplete, unknown target matches are empty,
and rule correspondence stays unknown without domain-confirmed mapping.
Retrieval does not establish semantic equivalence or normative authority.

Alternatives rejected: using language/title as edition metadata, merging the
two sets by rule/source name, a target replacing the parent's visibility/version
filter, silently filling an unknown version with all sources, or presenting a
semantic mapping without confirmed data. New structured DTO only; backend
HTTP/UI integration remains consumer work, no production UI claim here.
The facade revalidates copied DTOs. Same-edition comparison needs two known
distinct revisions or exact byte-version sets, not an unspecified publication
on one side. Cancellation/deadline is checked after the final snapshot and
result construction. The shared execution fingerprint also includes rerank
policy/provider identity; decomposition replay gets the same final guard.


### P03.M03.S01.T01 — One measured vector backend

ADR-0009 selects existing format2 ExactStore as the sole active/default
backend, expressly replacing automatic S1 A4.4 Qdrant and S3 pgvector
migrations. Identical5286x384 synthetic-scoped E5 fixture,33 queries,99
requests/mode at1/4/16 readers: exact hybrid p95 11.33/62.68/236.97ms;
Qdrant10.49/37.54/164.78; pgvector22.82/40.71/123.45; historical
Chroma138.60/745.95/3870.08. All overlap@10=1.0,0 ACL leaks; all four
pass30 fresh-process full-metadata/dense membership checks after deletion.

Qdrant original metadata needs lossless JSON-string serialization: nested
payload numbers changed bbox precision, caught by the stronger oracle.
Candidate timing was repeated after the fix. No ANN was served. The report
discloses native-vs-Docker topology, warm-scope limits, resource accounting
and unpriced CPU/storage/HA. Better isolated concurrency does not establish
a production requirement; retain existing storage without speculative
service/migration cost. T02/T03 still own adapter/writer/replay/cutover proof.
No API/DTO, production pipeline, backend pin or golden baseline changed.
See docs/reports/vector-stores-exact.md/json for all measurements and limits.

### P03.M03.S01.T02 — Selected exact adapter contracts

Keep one existing format2 implementation: index.add_document/remove_document
write immutable builds; ExactStore serves dense/lexical/count; retrieve owns
shared BM25/RRF. No wrapper pipeline, second vector store, payload DB or new
runtime dependency. Metadata predicates use existing boolean masks and
workspace/evidence-selected views. New required-notebook count uses the same
mask without materializing text. None/empty/unknown selections keep their
existing semantics; model/version guards and revocation are unchanged.

Contract testing exposed shallow nested metadata sharing: changing a returned
bbox/locator/section_path could mutate live rows or BM25-derived cache data.
make_hit and lexical_pool now deepcopy metadata, preserving wire fields and
values while preventing that mutation. Existing dense/RRF/studio callers
receive the same shape; copying on cache creation/top hits adds CPU/RAM cost
without changing ranking. Task24 timings describe its preceding commit, not
a fresh performance guarantee for this hardening.

Existing upsert is content-idempotent; parser/chunker revision replacement
publishes one new build with stable source IDs. Changed source bytes require
a new source identity rather than arbitrary replacement of immutable evidence.
Tests exercise real temp files, scoped delete, pinned versions, count/dense/
lexical parity, no-signal BM25, metadata isolation and failure before encoding.
Real cached E5 PDF ingestion/search/deletion passes three ranking modes with
public/DM/edition/date/foreign-workspace constraints. ANN remains off; T03 owns
additional replay, multiprocess writer/cutover/rollback proof.

### P03.M03.S01.T03 — Opt-in protected replay and atomic cutover

Explicit local checkpoint enables protected mode without changing established
live-pointer keys or unsealed legacy semantics. Sealed facts live in immutable
index/manifests/BUILD.json and build sidecars: whole vector/chunk file checksums,
per-source scope/epoch/logical hashes plus global row order and bounded probes.
Explicit full checkpoints persist separately from live-build garbage collection.
The current pointer/catalog and current monotonic source ledger remain control
state; protected missing state fails closed and never initializes old tombstones.
Only first intact legacy adoption may initialize a never-used empty ledger.

Replay re-encodes versioned chunks under the existing thread/flock writer lock,
validates count/dim/unit/finite vectors and sampled overlap>=0.95, then stages
without activating. Expected active version and effective source/provenance
identity guard one atomic pointer switch and rollback. Current revocations can
be filtered during replay; direct old revoked targets cannot activate. A full
checkpoint and current catalog support loss of live chunk/vector files; lost
control state must be restored from authoritative backup, never inferred.

Initial full gate exposed strict legacy-key and intentional unsealed-file
mutation contracts. Those old tests remained untouched: new protection is an
explicit operational mode with sidecars. Review also caught rebuild laundering
of corrupted carried private chunks, missing-ledger resurrection and a catalog
downgrade to base-only metadata. Protected reads/writers and schema validation
now reject all three, with regressions. Dense/fanout/RRF and API/DTO stay intact.

Actual cached E5 re-encoded2643x384 SRD chunks on a private copy in8.618s
(experiment wall time, not SLO). Two core API hosts plus worker agree on version,
count and full corpus hash; real SIGKILL immediately before/after replace leaves
complete old/new snapshots, pinned readers remain stable, rollback/forward and
cross-process writer serialization pass while readers serve. This is one local
POSIX filesystem, not deployed HTTP, independent hosts, power-loss or offsite
RPO proof. Runbook and docs/reports/index-replay.json record scope and limits.

### P03.M03.S02.T01 — Explicit embedding profiles and isolated shadow

Context: a model name/dimension does not distinguish tokenizer protocol or
same-dimension checkpoint revisions. Incremental reuse and reader caches could
otherwise compare vectors from different spaces. Immutable optional Hub revision
and a validated explicit model/dim/tokenizer/backend/normalization/query-prefix
profile now bind writers, readers and query loading. Captured operation settings
also determine published revision; views preserve identity and caches partition
by revision. Deletion keeps surviving vector identity; a full revision switch
re-encodes retained documents. Unknown legacy identity is never retroactively
pinned, and unknown-revision Chroma imports cannot claim a pin.

Decision: keep the current e5-small after a real isolated2643-row e5-base768
shadow (pinned d128750597153bb5987e10b1c3493a34e5a4502a). Golden25PASS ->26,
EN recall0.80159 ->0.92857, UK0.76768 ->0.74747; warm raw CPU encode p95
10.85 ->33.00ms, vector bytes double. No Pareto gain or agreed budget justifies
a forced migration. Historical document codec stays unchanged, RU reference
book is absent. Model-card passage-prefix optimization is a separate experiment.

Alternative: automatic in-place migration risks mixing identities and losing
rollback. Instead, qualify a separate data root, retain the primary and switch
process configuration only under quiescence/restart. Actual fresh-process core
API primary/shadow/primary readback passes without re-upload; current same-model
snapshot activation deliberately refuses cross-profile replacement. Primary
golden scoped/all remains zero regressions. CPU encode device is now explicit;
older replay timings predate that guarantee and are not a CPU baseline.
No API DTO, one-pipeline entry point, backend pin or release changed. Numeric
evidence and reproducible commands: docs/reports/embedding-shadow.{md,json}.

### P03.M03.S02.T02 — Separate generated context; no production activation

Context: historical layout-derived breadcrumbs mislabeled adjacent entries and
compressed vector margins. The new experiment generates a topic from the raw
chunk alone, without heading/neighbor propagation, and preserves raw citations.
Versioned generated context binds exact ID/text/metadata/scope/version/access
epoch plus pinned local model identity and token use. Invalid/stale records
fall back to raw. Citation views strip generated context; actual golden hits
are checked against raw text/full metadata. A BM25 experiment seam changes
only tokenizer input of the filtered pool; shared fusion/pipeline stays intact.

Actual local pinned flan-t5-small generated2643 contexts in128.974s and E5
re-encoded in43.380s. PASS25->27, mean recall0.59596->0.67761, but SAME31/
BETTER7/REGRESSION3: g005/g018 first ranks worsen and g036 recall12/12->7/12.
Decision: retain the experiment and numeric report, keep production disabled.
No production importer/enable switch or activatable shadow pointer exists.
Aggregate gain does not overrule evidence-completeness regressions.

Alternatives: mandatory context prefix or automatic enable after aggregate
PASS would hide per-case loss and repeat the earlier mistake. Neither is
adopted. Source-data hashes remain unchanged; context/vectors stay private
outside repo, hosted$0, offline generation bounds/limits are explicit. RU
corpus quality and timing/capacity remain unqualified. See
docs/reports/contextual-shadow.{md,json} for protocol, numbers and disposition.

### P03.M03.S02.T03 — Versioned generated navigation without wider evidence

Source-summary API reuses canonical source pools, briefing spread and existing
grounded answer/context/citation components. The result is explicitly generated,
bound to current source version and original raw references; section-label
topics are identified as source metadata. Insufficient input/provider or
invalid/uncited/refused output yields explicit absence. No summary is inserted
into indexing, retrieval or answering; no HTTP/frontend path is added to core.

A bounded32-entry engine-local single-flight cache keys exact input/policy scope,
version/epoch, request/model/provider and prompt. Current read/lease/input checks
apply before/after generation and on available/unavailable/cache responses.
Source replacement/permission changes cannot reuse the old summary. Review
caught an accidental requirement for export permission through the generic
derivative validator; navigation now uses read-only version/epoch checks, with
a read-allowed/export-denied regression. Returned nested values are deep copies.

Default8/max16 passages respect caller max_k; context2048, one512-token provider
call, SDK timeout and child deadline<=15s. Custom providers must honor that
contract; no arbitrary Python preemption or backend admission policy is claimed.
No persistence/new service or implicit paid provider. Existing API consumers
retain their contracts; new source-guide integration is opt-in.

Actual private synthetic fixture uses real CPU E5 upload/search and an explicit
deterministic extractive provider: available guide has valid versioned raw
references; cache/tenant/revocation/no-summary-in-evidence checks pass. Separate
actual pinned Flan inference emits9 sequence tokens without valid references,
so returns unavailable. Citation membership is not factual entailment; no hosted
model quality, automatic promotion, backend pin or deployment is claimed.
Contract/limits and numeric artifact: docs/source-summary.md and
docs/reports/source-summary.json.
