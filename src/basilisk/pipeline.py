"""Step 6 — Shared Q&A pipeline (CLI + external consumers).

ask.py's pipeline extracted verbatim: intent -> width ->
fanout_search(mode_fn) -> gate -> answer. Zero behavior change:
width-invariant + fail-safe rules live here once; ask.py is a thin CLI
wrapper and basilisk-server (separate repo) reuses run_query().

Core retrieve/llm/decide are called, never duplicated. Pure where possible:
width/mode resolution are pure; intent/gate stages keep their fail-safe
 fail-safe silenced (never raise); only retrieval + answer errors propagate.
Dependencies (provider, translator, detectors) are explicit and injectable
for tests — pass fakes via QueryOptions.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from . import cancel, diagnostics
from .cancel import OperationCancelled
from .context import MAX_K
from .credentials import Credentials, MissingKeyError
from .domain import (
    ONLY_DOMAIN,
    DomainAdapter,
    DomainRef,
    GroundingPolicy,
    domain_filter,
    resolve_adapter,
)
from .evidence import (
    EvidenceFilter,
    current_filters,
    evidence_scope,
    filter_hits,
    retain_candidates,
    within_corpus,
)
from .followup import Turn, recent, standalone_query
from .llm import LLMProvider, Usage, answer, answer_stream, context_budget, pack_context, refusal
from .passage_gate import GatePolicy, JevPassageGate, PassageGate, invoke
from .rerank import RerankPolicy, RerankProvider, rerank
from .retrieve import detect_query_lang, fanout_search, hybrid_search, per_book_search, search
from .rulesets import RulesetRef
from .screening import screen_hits

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryOptions:
    """Retrieval flags (mirror ask.py CLI) + injectable deps for tests.

    None means "production default" (real detector/gate/translator).
    Fakes keep unit tests offline: no index, no API keys.
    """

    k: int | None = None
    gate_k: int | None = None
    # Ceiling from the caller's ExecutionBudget (P01.M01.S01.T01); caps the
    # intent defaults (k 5/15, width 10/20) as well as explicit values.
    max_k: int = MAX_K
    # Domain filter: ONLY_DOMAIN = BASILISK_DOMAIN or the only registered
    # adapter (ADR-0002); None = every domain in the index.
    system: DomainRef = ONLY_DOMAIN
    sourcebooks: list[str] | None = None
    # Notebook scope (TZ A4.3): None = the shared library only; an id
    # searches that notebook's sources and nothing else.
    notebook: str | None = None
    use_vec: bool = False
    use_per_book: bool = False
    use_gate: bool = False
    use_intent: bool = True
    content_only: bool = False
    # Per-request keys (BYOK): the Jev judge key comes from here, never from
    # os.environ. LLM provider keys are bound when the provider is built.
    credentials: Credentials = field(default_factory=Credentials)
    # Injectable deps (all optional, default to production behavior).
    # detect_fn: decide.IntentRouter; gate_fn: decide.PassageJudge.
    detect_fn: Callable | None = None
    gate_fn: Callable | None = None
    kept_fn: Callable | None = None
    fanout_fn: Callable | None = None
    translator: Any | None = None
    lang_map: dict[str, str] | None = None
    query_lang_detect_fn: Callable | None = None
    # Answer language chosen by the caller; None -> the query language
    # detected once by retrieve() (TZ C9.5).
    answer_lang: str | None = None
    # Conversation so far (TZ A7.4): reaches the answer prompt as reference.
    history: tuple[Turn, ...] = ()
    # What retrieval searches for instead of the raw query (a follow-up
    # rewritten into a standalone question). Retrieval-only, like
    # translation: intent, the gate and the answer keep the raw query.
    search_query: str | None = None
    # Where intent/gate decisions are recorded (decisions.py); None = nowhere.
    decision_sink: Any | None = None
    ruleset: RulesetRef | None = None
    compare_editions: bool = False
    evidence_filters: tuple[EvidenceFilter, ...] = ()
    workspace: str | None = None
    passage_gate: PassageGate | None = None
    gate_policy: GatePolicy = field(default_factory=GatePolicy)
    rerank_provider: RerankProvider | None = None
    rerank_policy: RerankPolicy = field(default_factory=RerankPolicy)
    rerank_guard: Callable[[list[dict[str, Any]]], None] | None = None


@dataclass(frozen=True)
class Retrieval:
    """Answer-ready retrieval: hits + everything answer() needs."""

    hits: list[dict] = field(default_factory=list)
    gated: list[dict] | None = None  # raw gate records; None when gate off/failed
    intent: str = "default"
    list_all: bool = False
    k: int = 5
    width: int = 5
    query_lang: str | None = None  # detected ISO code; None = undetectable
    intent_confidence: float | None = None  # None = intent off/failed
    gate_status: str = "off"  # decide.GateStatus: off / ok / degraded / failed
    conflicts: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class QueryResult:
    """Full pipeline output: retrieval fields + generated answer."""

    query: str = ""
    answer: str = ""
    hits: list[dict] = field(default_factory=list)
    gated: list[dict] | None = None
    intent: str = "default"
    list_all: bool = False
    k: int = 5
    width: int = 5
    query_lang: str | None = None
    intent_confidence: float | None = None
    gate_status: str = "off"


def _sink_kw(sink: Any | None) -> dict[str, Any]:
    """`sink=` only when one is installed. Pure. Judges replaced in tests
    or by consumers keep their pre-C3.4 signature working."""
    return {} if sink is None else {"sink": sink}


def _ruleset_kw(opts: QueryOptions) -> dict[str, Any]:
    """Only pass new options for an explicitly selected rules query. Pure."""
    return ({} if opts.ruleset is None else
            {"ruleset": opts.ruleset, "compare_editions": opts.compare_editions})


def resolve_intent(query: str, *, use_intent: bool = True,
                   detect_fn: Callable | None = None,
                   jev_api_key: str | None = None) -> tuple[str, bool]:
    """Intent label -> (intent, list_all). Fail-safe: any error -> default.

    list_all needs confidence >= INTENT_CONFIDENCE_MIN; out_of_scope/chitchat
    change behavior only for a domain that lists them in refuse_intents
    (D&D does not: measured false positives would refuse valid questions).
    Pure given detect_fn.
    """
    intent, list_all, _ = resolve_intent_detail(query, use_intent=use_intent,
                                                detect_fn=detect_fn,
                                                jev_api_key=jev_api_key)
    return intent, list_all


def resolve_intent_detail(query: str, *, use_intent: bool = True,
                          detect_fn: Callable | None = None,
                          jev_api_key: str | None = None,
                          adapter: DomainAdapter | None = None,
                          sink: Any | None = None
                          ) -> tuple[str, bool, float | None]:
    """resolve_intent + the detector's confidence for the debug panel.

    Confidence is reported even when the label does not change behavior
    (low-confidence list_all, out_of_scope); None when intent is off or the
    detector failed. Same fail-safe as resolve_intent. No judge key means
    no judge: skipped quietly, not warned on every request (TZ C8.2).
    """
    if not use_intent:
        return "default", False, None
    try:
        from .decide import INTENT_CONFIDENCE_MIN, detect_intent

        det = (detect_fn(query) if detect_fn
               else detect_intent(query, api_key=jev_api_key,
                                  adapter=adapter, **_sink_kw(sink)))
        log.info("[intent: %s %.2f]", det["intent"], det["confidence"])
        confidence = round(float(det["confidence"]), 3)
        sure = det["confidence"] >= INTENT_CONFIDENCE_MIN
        if det["intent"] == "list_all" and sure:
            return "list_all", True, confidence
        refuse = adapter.refuse_intents if adapter is not None else frozenset()
        if det["intent"] in refuse and sure:
            return det["intent"], False, confidence
        return "default", False, confidence
    except OperationCancelled:
        raise
    except MissingKeyError:
        log.debug("[intent routing off: no judge key]")
    except Exception as e:
        log.warning("[intent routing skipped (%s)]", type(e).__name__)
        diagnostics.degrade("intent")
    return "default", False, None


def resolve_width(intent: str, *, k: int | None = None,
                  gate_k: int | None = None,
                  use_gate: bool = False) -> tuple[int, int]:
    """(k, width): explicit flags win; otherwise intent decides. Pure.

    Gate judges breadth (20 list / 10 otherwise — fireball sat at rank
    ~6-10); without the gate width is irrelevant, retrieve exactly k.
    """
    resolved_k = k if k is not None else (15 if intent == "list_all" else 5)
    if use_gate:
        width = (gate_k if gate_k is not None
                 else (20 if intent == "list_all" else 10))
    else:
        width = resolved_k
    return resolved_k, width


def resolve_mode_fn(*, per_book: bool = False, vec: bool = False,
                    list_all: bool = False) -> Callable:
    """Retrieval mode: per-book coverage > vec-only > hybrid default. Pure.

    list_all goes vec-only: measured hybrid HURTS lists (vec 6-7/9 vs hyb
    3/9 — BM25 rewards the rare category word in monster lore).
    """
    if per_book:
        return per_book_search
    if vec or list_all:
        return search
    return hybrid_search


@dataclass(frozen=True)
class GateOutcome:
    hits: list[dict]  # what reaches the answer prompt
    gated: list[dict] | None  # judge records; None when off or failed
    status: str  # decide.GateStatus


def run_gate(query: str, hits: list[dict], *, use_gate: bool = False,
             gate_fn: Callable | None = None,
             kept_fn: Callable | None = None,
             jev_api_key: str | None = None,
             sink: Any | None = None,
             fail_closed: bool = False,
             passage_gate: PassageGate | None = None,
             policy: GatePolicy | None = None) -> GateOutcome:
    """Jev gate before generation, with its status (TZ C8.1).

    Unjudged passages (route "error") never reach the prompt. When nothing
    could be judged, the domain's policy decides: fail open (ungated
    hits, today's default) or, for STRICT grounding, fail closed (no
    passages -> "Not found"). Never raises.
    """
    policy = policy or GatePolicy()
    if not use_gate:
        return GateOutcome([] if policy.require_verification else hits, None, "off")
    required = fail_closed or policy.require_verification
    try:
        port = passage_gate or JevPassageGate(gate_fn, kept_fn, jev_api_key, sink)
        if required and not port.capabilities.verifies_evidence:
            return GateOutcome([], None, "off")
        outcome = invoke(port, query, hits, policy)
        status, gated = outcome.status, outcome.records
        if status == "ok" and not port.capabilities.verifies_evidence:
            status = "degraded"
    except OperationCancelled:
        raise
    except Exception as e:
        log.warning("[jev gate failed (%s)]", type(e).__name__)
        status, gated = "failed", None
    if status == "failed":
        log.warning("[jev gate: nothing judged; %s]",
                    "no passages (fail closed)" if required
                    else "using ungated hits")
        return GateOutcome([] if required else hits, None, "failed")
    if required and status == "off":
        return GateOutcome([], None, "off")
    return GateOutcome(outcome.hits, gated, status)


def apply_gate(query: str, hits: list[dict], *, use_gate: bool = False,
               gate_fn: Callable | None = None,
               kept_fn: Callable | None = None,
               jev_api_key: str | None = None,
               sink: Any | None = None
               ) -> tuple[list[dict], list[dict] | None]:
    """run_gate as (hits, gated), fail-open. Fail-safe: errors -> ungated."""
    out = run_gate(query, hits, use_gate=use_gate, gate_fn=gate_fn,
                   kept_fn=kept_fn, jev_api_key=jev_api_key, sink=sink)
    return out.hits, out.gated


def search_text(query: str, history: tuple[Turn, ...], provider: LLMProvider,
                rewrite_fn: Callable | None = None) -> str:
    """What retrieval searches for in a conversation (TZ A7.4): the
    follow-up rewritten into a standalone question. Fail-safe: a provider
    error or an implausible rewrite searches with the raw query and notes
    the fallback ("rewrite"); cancellation still propagates."""
    if not recent(history):
        return query
    try:
        with diagnostics.stage("rewrite"):
            text = (rewrite_fn or standalone_query)(query, history, provider)
    except OperationCancelled:
        raise
    except Exception as e:
        log.warning("follow-up rewrite failed (%s); raw query", type(e).__name__)
        diagnostics.degrade("rewrite")
        return query
    diagnostics.note_standalone(text)
    return text


def retrieve(query: str, opts: QueryOptions = QueryOptions()) -> Retrieval:
    """One shared pipeline with a request-local conjunctive evidence view."""
    with evidence_scope(opts.evidence_filters):
        return _retrieve_filtered(query, opts)


def _retrieve_filtered(query: str, opts: QueryOptions) -> Retrieval:
    """Intent -> width -> fanout_search(mode_fn) -> gate. No generation.

    Translation fan-out is RETRIEVAL-only: the gate below keeps the RAW
    query. Width-invariant: the gate never sees more than width candidates.
    """
    system = domain_filter(opts.system)
    adapter = resolve_adapter(system)
    jev_key = opts.credentials.typesafe
    cancel.check("intent")
    with diagnostics.stage("intent"):
        intent, list_all, confidence = resolve_intent_detail(
            query, use_intent=opts.use_intent, detect_fn=opts.detect_fn,
            jev_api_key=jev_key, adapter=adapter, sink=opts.decision_sink)
    resolved_k, width = resolve_width(intent, k=opts.k, gate_k=opts.gate_k,
                                      use_gate=opts.use_gate)
    resolved_k, width = min(resolved_k, opts.max_k), min(width, opts.max_k)
    mode_fn = resolve_mode_fn(per_book=opts.use_per_book, vec=opts.use_vec,
                              list_all=list_all)
    # One language detection per request (TZ C9.5): fan-out and the answer
    # prompt reuse it instead of detecting again.
    with diagnostics.stage("language"):
        query_lang = detect_query_lang(query, opts.query_lang_detect_fn)
    if intent in adapter.refuse_intents:
        # The domain answers this intent without context (C8.2).
        return Retrieval(intent=intent, k=resolved_k, width=width,
                         query_lang=query_lang, intent_confidence=confidence)
    fanout = opts.fanout_fn or fanout_search
    selection: dict[str, Any] = {}
    if opts.ruleset is not None:
        opts.ruleset.require_edition()
        if system is not None and system != opts.ruleset.system:
            raise ValueError("ruleset system does not match the selected domain")
        selection = {"ruleset": opts.ruleset, "compare_editions": opts.compare_editions}
    elif opts.compare_editions:
        raise ValueError("compare_editions requires an explicit ruleset")
    cancel.check("search")
    # "search" includes the fan-out translations, also timed as "translate".
    with diagnostics.stage("search"):
        hits = fanout(opts.search_query or query, k=width, system=system,
                      sourcebooks=opts.sourcebooks,
                      content_only=opts.content_only, search_fn=mode_fn,
                      translator=opts.translator, lang_map=opts.lang_map,
                      detect_fn=lambda _q: query_lang,
                      notebook=opts.notebook, **selection)
        if opts.ruleset is not None:
            # An injected port must not bypass edition isolation before the gate.
            hits = [h for h in hits if opts.ruleset.matches(
                h.get("metadata") or {}, compare_editions=opts.compare_editions)]
    def scoped(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [h for h in filter_hits(candidates, current_filters()) if within_corpus(
            h.get("metadata") or {}, notebook=opts.notebook, workspace=opts.workspace,
            sources=opts.sourcebooks, system=system, content_only=opts.content_only)]

    hits = scoped(hits)
    # Local screening is always on, independent of the optional paid Jev gate.
    # STRICT never forwards flagged evidence to either judge or generator.
    strict = adapter.grounding is GroundingPolicy.STRICT
    hits = screen_hits(hits, strict=strict)
    if opts.rerank_provider is not None:
        if opts.rerank_guard is not None:
            opts.rerank_guard(hits)
        with diagnostics.stage("rerank"):
            hits = rerank(query, hits, opts.rerank_provider, opts.rerank_policy)
        if opts.rerank_guard is not None:
            opts.rerank_guard(hits)
    canonical = deepcopy(hits)
    cancel.check("gate")
    with diagnostics.stage("gate"):
        gated = run_gate(query, hits, use_gate=opts.use_gate,
                         gate_fn=opts.gate_fn, kept_fn=opts.kept_fn,
                         jev_api_key=jev_key, sink=opts.decision_sink,
                         fail_closed=adapter.grounding is GroundingPolicy.STRICT,
                         passage_gate=opts.passage_gate, policy=opts.gate_policy)
    if gated.status in ("degraded", "failed"):
        diagnostics.degrade("gate")
    def selected(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        safe = scoped(retain_candidates(candidates, canonical))
        if opts.ruleset is not None:
            safe = [h for h in safe if opts.ruleset.matches(
                h.get("metadata") or {}, compare_editions=opts.compare_editions)]
        return screen_hits(safe, strict=strict)

    conflicts = selected([record["hit"] for record in gated.gated or []
        if gated.status in ("ok", "degraded") and record.get("route") == "conflicting_evidence"
        and isinstance(record.get("hit"), dict)])
    safe = retain_candidates([*selected(gated.hits), *conflicts], canonical)
    return Retrieval(hits=safe, conflicts=conflicts,
                     gated=gated.gated, intent=intent,
                     list_all=list_all, k=resolved_k, width=width,
                     query_lang=query_lang,
                     intent_confidence=confidence,
                     gate_status=gated.status)


def generate(query: str, res: Retrieval, provider: LLMProvider,
             opts: QueryOptions = QueryOptions(),
             on_usage: Callable[[Usage], None] | None = None) -> str:
    """Answer from a finished retrieval with the RAW query and the domain's
    prompt. Split from run_query so callers can tell retrieval errors from
    provider errors (basilisk.api) without re-composing the pipeline."""
    hits = filter_hits(res.hits, opts.evidence_filters)
    if (opts.ruleset is not None or opts.evidence_filters
            or opts.gate_policy.require_verification or res.conflicts) and not pack_context(
            hits, context_budget(provider), conflicts=res.conflicts).used:
        return refusal(opts.answer_lang or res.query_lang)
    return answer(query, hits, provider, list_all=res.list_all,
                  adapter=resolve_adapter(domain_filter(opts.system)),
                  answer_lang=opts.answer_lang or res.query_lang,
                  on_usage=on_usage, history=opts.history, conflicts=res.conflicts,
                  **_ruleset_kw(opts))


def generate_stream(query: str, res: Retrieval, provider: LLMProvider,
                    opts: QueryOptions = QueryOptions(),
                    on_usage: Callable[[Usage], None] | None = None
                    ) -> Iterator[str]:
    """generate() as provider chunks (same prompt, same domain)."""
    hits = filter_hits(res.hits, opts.evidence_filters)
    if (opts.ruleset is not None or opts.evidence_filters
            or opts.gate_policy.require_verification or res.conflicts) and not pack_context(
            hits, context_budget(provider), conflicts=res.conflicts).used:
        return iter((refusal(opts.answer_lang or res.query_lang),))
    return answer_stream(query, hits, provider, list_all=res.list_all,
                         adapter=resolve_adapter(domain_filter(opts.system)),
                         answer_lang=opts.answer_lang or res.query_lang,
                         on_usage=on_usage, history=opts.history, conflicts=res.conflicts,
                         **_ruleset_kw(opts))


def run_query(query: str, provider: LLMProvider,
              opts: QueryOptions = QueryOptions()) -> QueryResult:
    """Full pipeline: retrieve() then answer() with the RAW query.

    Answer errors propagate (CLI prints exit 1, basilisk-server returns an
    error envelope) — only intent/gate stages are fail-safe silenced.
    """
    res = retrieve(query, opts)
    text = generate(query, res, provider, opts)
    return QueryResult(query=query, answer=text, hits=res.hits,
                       gated=res.gated, intent=res.intent,
                       list_all=res.list_all, k=res.k, width=res.width,
                       query_lang=res.query_lang,
                       intent_confidence=res.intent_confidence,
                       gate_status=res.gate_status)
