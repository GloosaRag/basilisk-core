"""Public facade of the basilisk core — the only module consumers import.

Why (TZ C10.1, audit CORE-11): the server would otherwise import internal
modules and QueryOptions, which mixes request parameters with test hooks.
This module exposes a stable surface — frozen Pydantic DTOs, RagEngine and
typed errors with codes — while retrieve/pipeline/llm stay free to change.

One engine per process: Settings are process-wide (basilisk.settings), so
RagEngine(settings) installs them for everything it calls. API keys are
per request (Credentials), never process state.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Any, Literal, TypeVar, cast
from urllib.parse import quote
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import __version__, cancel, citations, diagnostics, lifecycle
from ._cache import KeyedCache
from .authority import (
    MAX_CLAIMS,
    AuthorityClaim,
    AuthorityDecision,
    AuthorityRequest,
    resolve_authority,
)
from .cancel import CancelToken, OperationCancelled
from .cancel import check as check_cancel
from .cancel import scope as cancel_scope
from .comparison import RulesetTarget
from .context import (
    MAX_K,
    NOTEBOOK_ID_PATTERN,
    AuthorizedCorpus,
    ExecutionBudget,
    ExecutionContext,
    TraceContext,
)
from .corpora import PublicCorpusSpec, PublicLicense, workspace_scope
from .credentials import ENV_NAMES, Credentials
from .decompose import (
    DecompositionPolicy,
    DecompositionState,
    PlanRequest,
    QueryPlanner,
    SubqueryPlan,
    compile_plan,
)
from .domain import (
    ONLY_DOMAIN,
    DomainRef,
    GroundingPolicy,
    domain_filter,
    get_adapter,
    list_adapters,
    resolve_adapter,
)
from .evidence import EvidenceFilter, SourceMetadata, SourceVersion, evidence_scope, within_corpus
from .followup import Turn
from .lifecycle import AccessRequest, SourceLease, SourceRevokedError
from .llm import (
    Attempt,
    LLMProvider,
    RoutedProvider,
    Usage,
    abstains,
    answer,
    context_budget,
    make_provider,
    pack_context,
    prompt_version,
    refusal,
    uses_line_locators,
)
from .ocr import OcrEngine, build_default_ocr_engine
from .parsers import (
    DocumentFormat,
    DocumentParseError,
    EmptyParseError,
    ParsedBlock,
    ParsedDocument,
    ParseLimitError,
    ParserLimits,
    parse_document,
)
from .passage_gate import (
    GateCapabilities,
    GatePolicy,
    GateResult,
    JevPassageGate,
    LocalThresholdGate,
    NoOpPassageGate,
    PassageGate,
)
from .pipeline import (
    QueryOptions,
    Retrieval,
    generate,
    generate_stream,
    retrieve,
    search_text,
)
from .rerank import (
    CrossEncoderReranker,
    RerankPolicy,
    RerankProvider,
    RerankRequest,
    RerankScores,
)
from .retrieve import open_index, split_width
from .rulesets import RulesetRef
from .screening import ScreeningSignal, inspect_hit, screen_hits
from .settings import Settings, configure, get_settings
from .store import IndexFormatError
from .verification import (
    ClaimVerdict,
    EvidenceSpan,
    VerificationResult,
    VerificationUsage,
    publish_strict,
)
from .verification import verify as verify_claims

log = logging.getLogger(__name__)

MAX_QUERY_CHARS = 2000
MAX_HISTORY_TURNS = 20
MAX_HISTORY_CHARS = 20_000

ProviderName = Literal["gemini", "groq", "anthropic", "openai"]


# ---------------------------------------------------------------- errors
class BasiliskError(Exception):
    """Base of facade errors; `code` is stable for API envelopes."""

    code = "INTERNAL_ERROR"


class UnknownDomainError(BasiliskError, ValueError):
    code = "UNKNOWN_DOMAIN"


class IndexNotReadyError(BasiliskError):
    code = "INDEX_NOT_READY"


class RetrievalError(BasiliskError):
    code = "RETRIEVAL_ERROR"


class DecompositionError(BasiliskError):
    code = "DECOMPOSITION_FAILED"


class DecompositionStaleError(DecompositionError):
    code = "DECOMPOSITION_STALE"


class DecompositionBusyError(DecompositionError):
    code = "DECOMPOSITION_BUSY"


class ProviderError(BasiliskError):
    code = "PROVIDER_ERROR"


class MissingCredentialsError(ProviderError):
    code = "MISSING_API_KEY"


class CancelledError(BasiliskError):
    """The caller cancelled the request (CancelToken.cancel())."""

    code = "CANCELLED"


class DeadlineExceededError(BasiliskError):
    """The request ran past its CancelToken deadline."""

    code = "DEADLINE_EXCEEDED"


class UnsupportedDocumentError(BasiliskError, ValueError):
    """Unsupported declared format, damaged, encrypted or unsafe input."""

    code = "UNSUPPORTED_FORMAT"


class ScannedDocumentError(BasiliskError, ValueError):
    """Mostly scans / OCR layers; resend with allow_scanned to index it."""

    code = "SCANNED_DOCUMENT"


class OcrBudgetError(BasiliskError):
    """The upload needs more OCR pages than the configured budget."""

    code = "OCR_PAGE_LIMIT"


class EmptyDocumentError(BasiliskError, ValueError):
    code = "EMPTY_DOCUMENT"


class DocumentNotFoundError(BasiliskError):
    code = "DOCUMENT_NOT_FOUND"


class IngestError(BasiliskError):
    """An unexpected failure while parsing or indexing a document; the
    index is unchanged (a build switches only when complete)."""

    code = "INGEST_ERROR"


class ScopeError(BasiliskError, ValueError):
    """The request asks for more than its ExecutionContext grants: another
    notebook, the library from a notebook corpus, or a k over the budget."""

    code = "SCOPE_VIOLATION"


class ReviewDeniedError(BasiliskError):
    """Quarantined text needs a separate, current owner-review grant."""

    code = "REVIEW_DENIED"


class PublicCorpusConflictError(BasiliskError):
    code = "PUBLIC_CORPUS_CONFLICT"


class AccessRevokedError(BasiliskError):
    code = "ACCESS_REVOKED"


class EvidencePolicyError(BasiliskError):
    code = "EVIDENCE_POLICY_UNAVAILABLE"


def _stopped(e: OperationCancelled) -> BasiliskError:
    cls = CancelledError if e.reason == "cancelled" else DeadlineExceededError
    return cls(str(e))


# ------------------------------------------------------------------ DTOs
class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SearchRequest(_Model):
    """Retrieval parameters (mirror the CLI flags)."""

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    # None -> BASILISK_DOMAIN or the only registered domain; "all" -> every
    # domain in the index; otherwise an adapter id.
    domain: str | None = None
    # None -> every source of the domain; [] -> nothing (honest empty).
    sources: list[str] | None = None
    # None -> the shared library only; an id -> that notebook's sources
    # only, never the library or another notebook (TZ A4.3).
    notebook: str | None = Field(default=None, pattern=NOTEBOOK_ID_PATTERN)
    k: int | None = Field(default=None, ge=1, le=MAX_K)
    content_only: bool = False
    use_intent: bool = True
    vector_only: bool = False
    per_source: bool = False
    use_gate: bool = False
    gate_k: int | None = Field(default=None, ge=1, le=MAX_K)
    # Explicit rules mode. None preserves general document retrieval; it
    # makes no claim to have selected a normative rules edition.
    ruleset: RulesetRef | None = None
    compare_editions: bool = False
    evidence_filter: EvidenceFilter | None = None

    @model_validator(mode="after")
    def _ruleset_selection(self) -> SearchRequest:
        if self.ruleset is not None:
            self.ruleset.require_edition()
            if self.domain is not None and self.domain != self.ruleset.system:
                raise ValueError("ruleset system must match domain")
        elif self.compare_editions:
            raise ValueError("compare_editions requires an explicit ruleset")
        return self

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query is blank")
        return v


class RulesetComparisonRequest(SearchRequest):
    left: RulesetTarget
    right: RulesetTarget

    @model_validator(mode="after")
    def _two_targets(self) -> RulesetComparisonRequest:
        if self.ruleset is not None or self.compare_editions:
            raise ValueError("comparison uses two explicit targets, not a broad edition flag")
        if self.left.ruleset.system != self.right.ruleset.system:
            raise ValueError("compare editions/versions of one explicit system")
        if self.domain is not None and self.domain != self.left.ruleset.system:
            raise ValueError("comparison system must match domain")
        if self.left.identity() == self.right.identity():
            raise ValueError("comparison requires two distinct edition/version targets")
        if self.left.ruleset.edition == self.right.ruleset.edition:
            a, b = self.left.ruleset, self.right.ruleset
            revisions = any(
                x is not None and y is not None and x != y
                for x, y in (
                    (a.content_revision, b.content_revision),
                    (a.rules_pack_version, b.rules_pack_version),
                )
            )
            exact_sources = (
                bool(self.left.source_versions)
                and bool(self.right.source_versions)
                and set(self.left.source_versions or ()) != set(self.right.source_versions or ())
            )
            if not revisions and not exact_sources:
                raise ValueError("select two explicit revisions or byte versions for one edition")
        return self


class HistoryTurn(_Model):
    """One earlier turn of the conversation (TZ A7.4)."""

    role: Literal["user", "assistant"]
    text: str = Field(max_length=MAX_HISTORY_CHARS)


class ExecutionPolicy(_Model):
    """What the backend allows this call (T02): a route, the providers it
    may try, and the budget. The core executes it and reports actual usage;
    it never decides who may be called."""

    route: Literal["simple", "complex", "strict"] = "simple"
    # Ordered; empty -> the request's own provider. The backend filters
    # this to the providers it has keys for.
    providers: tuple[ProviderName, ...] = ()
    max_attempts: int = Field(default=1, ge=1, le=4)
    # Overrides the provider's CONTEXT budget; None -> the provider's.
    context_tokens: int | None = Field(default=None, ge=1)
    # Reserved for the answer so history cannot spend the whole prompt.
    completion_reserve_tokens: int = Field(default=1024, ge=1)


class AskRequest(SearchRequest):
    """Retrieval + generation with the named provider."""

    provider: ProviderName = "gemini"
    # ISO 639-1 code of the answer language; None -> the query's language
    # (detected once per request, TZ C9.5), English when it is unknown.
    answer_lang: str | None = Field(default=None, pattern=r"^[a-z]{2}$")
    # Earlier turns, oldest first. A follow-up is rewritten into a
    # standalone question for retrieval only; the answer prompt sees the
    # last turns as reference. [] = a single question (unchanged prompt).
    history: list[HistoryTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)
    # None: the domain's grounding. An explicit mode may only strengthen
    # it, never weaken it (TZ A1.3/A6.3).
    mode: Literal["loose", "standard", "strict"] | None = None
    # None: one provider (today's behavior). The backend's allowed policy
    # adds fallback and the budget (T02).
    policy: ExecutionPolicy | None = None


class BriefRequest(_Model):
    """A briefing of a notebook's sources (TZ A8.1)."""

    notebook: str = Field(pattern=NOTEBOOK_ID_PATTERN)
    domain: str | None = None
    # None -> every source of the notebook; [] -> nothing.
    sources: list[str] | None = None
    provider: ProviderName = "gemini"
    answer_lang: str | None = Field(default=None, pattern=r"^[a-z]{2}$")
    # Passages across all sources (split equally between them).
    max_passages: int = Field(default=24, ge=1, le=MAX_K)


class Hit(_Model):
    id: str | None
    text: str
    source: str | None
    page: int | None
    page_type: str | None
    lang: str | None
    system: str | None = None
    edition: str | None = None
    content_revision: str | None = None
    rules_pack_version: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    locator: str | None = None
    # OCR provenance (P02.M02.S02.T02): False/None for text pages.
    ocr: bool = False
    ocr_engine: str | None = None
    ocr_engine_version: str | None = None
    ocr_confidence: float | None = None
    ocr_quality: str | None = None
    ocr_lang: str | None = None
    score: float


class ScreeningReviewHit(Hit):
    """Separate inspection DTO; existing search/ask Hit wire fields stay stable."""

    screening: ScreeningSignal
    source_version: str | None = None


class ScreeningReviewRequest(_Model):
    source_id: str = Field(min_length=1, max_length=128)
    # Continuations are bound to the build; a switch requires starting again.
    after_chunk_id: str | None = Field(default=None, min_length=1, max_length=512)
    build_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def _continuation(self) -> ScreeningReviewRequest:
        if self.after_chunk_id is not None and self.build_id is None:
            raise ValueError("a screening continuation requires build_id")
        return self


class ScreeningReviewResult(_Model):
    source_id: str
    build_id: str
    hits: list[ScreeningReviewHit] = Field(default_factory=list)
    next_after_chunk_id: str | None = None


class TokenUsage(_Model):
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    # T04: provider prompt-cache reads, provider-specific counts, and
    # whether the numbers are the provider's or the core's estimate.
    cached_input_tokens: int | None = None
    extra: dict[str, int] = Field(default_factory=dict)
    source: Literal["actual", "estimated"] = "actual"


class ProviderAttempt(_Model):
    """One provider attempt, linked to the call's request id (T02)."""

    provider: str
    model: str | None = None
    outcome: Literal["succeeded", "failed", "skipped"] = "succeeded"
    error: str | None = None
    request_id: str | None = None


class Diagnostics(_Model):
    """Why the result looks the way it does (C10.2): the client's debug
    panel is built from these fields only."""

    request_id: str | None = None
    # Fail-safe stages that fell back: "translate" (raw query where a
    # translation was due), "intent" (judge failed), "gate".
    degraded: list[str] = Field(default_factory=list)
    # Stage wall time: intent, language, search (incl. translate),
    # translate, gate, generate (ask only).
    timings_ms: dict[str, int] = Field(default_factory=dict)
    # Target language -> the text searched for it (fan-out variants).
    retrieval_queries: dict[str, str] = Field(default_factory=dict)
    # ask with history: the standalone question retrieval searched for.
    standalone_query: str | None = None
    # ask only: the system prompt used, and the CONTEXT packing (C9.4).
    prompt_version: str | None = None
    used_hits: int | None = None
    dropped_hits: int | None = None
    usage: TokenUsage | None = None  # as the provider reported it (C9.2)
    # T02: the route the backend allowed and every provider attempt.
    route: Literal["simple", "complex", "strict"] | None = None
    provider_attempts: list[ProviderAttempt] = Field(default_factory=list)
    # T04: a ready-answer cache hit (None: cache off).
    cache: Literal["hit", "miss"] | None = None


class SearchResult(_Model):
    query: str
    domain: str | None  # resolved domain id; None = every domain
    hits: list[Hit]
    intent: str
    intent_confidence: float | None
    list_all: bool
    k: int
    width: int
    query_lang: str | None
    gate_total: int | None  # None = gate off or failed (fail-safe)
    gate_kept: int | None
    # off / ok / degraded (some passages unjudged or a fallback model) /
    # failed (nothing judged: fail open, or closed under STRICT) — C8.1.
    gate_status: Literal["off", "ok", "degraded", "failed"] = "off"
    diagnostics: Diagnostics | None = None


class SubqueryEvidence(_Model):
    query: str
    result: SearchResult | None = None
    error_code: str | None = None
    reused: bool = False


class DecomposedSearchResult(_Model):
    query: str
    run_id: str
    steps: list[SubqueryEvidence]
    status: Literal["complete", "partial", "failed"]
    candidates_reserved: int
    candidate_limit: int
    planner_tokens_reserved: int
    planner_tokens_used: int


class ComparedPassage(_Model):
    chunk_id: str
    source_id: str
    source_version: str | None
    ruleset: RulesetRef


class RulesetEvidence(_Model):
    target: RulesetTarget
    result: SearchResult
    passages: list[ComparedPassage]
    status: Literal["found", "not_found"]
    source_versions_complete: bool


class RulesetComparisonResult(_Model):
    query: str
    left: RulesetEvidence
    right: RulesetEvidence
    candidates_reserved: int
    mapping_status: Literal["unknown"] = "unknown"
    mapping_reason: Literal["no_confirmed_rule_correspondence"] = "no_confirmed_rule_correspondence"


class Citation(_Model):
    """One `[book, p.N]` of the answer resolved to a passage the prompt
    carried (C9.3)."""

    marker: str
    chunk_id: str | None
    source_id: str
    title: str
    page_label: str | None
    section: str | None = None
    quote: str
    bbox: list[list[float]] | None = None
    # Provenance (P02.M01.S01.T01): additive optional fields.
    page_index: int | None = None
    section_path: list[str] = Field(default_factory=list)
    source_version: str | None = None
    parser_version: str | None = None
    chunker_version: str | None = None
    language: str | None = None
    edition: str | None = None
    system: str | None = None
    content_revision: str | None = None
    rules_pack_version: str | None = None
    bbox_convention: str | None = None
    acl_scope: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    locator: str | None = None
    # OCR provenance (P02.M02.S02.T02): additive optional fields.
    ocr: bool = False
    ocr_engine: str | None = None
    ocr_engine_version: str | None = None
    ocr_confidence: float | None = None
    ocr_quality: str | None = None
    ocr_lang: str | None = None


class CitationNotice(_Model):
    """A warning about a cited passage that survived resolution, e.g. a
    page recognized by OCR whose text may contain errors."""

    code: str
    source_id: str
    page_label: str | None
    chunk_id: str | None
    message: str


class AskResult(SearchResult):
    answer: str
    provider: str
    model: str
    latency_ms: int
    # Machine refusal signal (C9.6): a STANDARD/STRICT domain had no
    # passage, so `answer` is the fixed "not found" text and no provider
    # was called.
    abstained: bool = False
    # The model said the passages do not answer (C9.3).
    not_found: bool = False
    # Markers resolved against the passages in the prompt, and markers
    # that match none of them (a page the model made up).
    citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    notices: list[CitationNotice] = Field(default_factory=list)
    # Claim support per answer segment (P03.M02.S01.T01). None for a
    # LOOSE answer, which never runs the verifier.
    verification: VerificationResult | None = None
    # Effective grounding mode (P03.M02.S01.T02).
    mode: Literal["loose", "standard", "strict"] = "loose"


class BriefResult(_Model):
    notebook: str
    domain: str
    text: str  # Markdown with [book, p.N] markers
    sources: list[str]  # documents the briefing drew from
    passages: int  # passages the prompt carried
    provider: str
    model: str
    latency_ms: int
    abstained: bool = False  # no passage: fixed refusal, no provider call
    citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    notices: list[CitationNotice] = Field(default_factory=list)
    diagnostics: Diagnostics | None = None


class SourceSummaryRequest(_Model):
    source_id: str = Field(min_length=1, max_length=128)
    provider: ProviderName = "gemini"
    answer_lang: str | None = Field(default=None, pattern=r"^[a-z]{2}$")
    max_passages: int = Field(default=8, ge=1, le=16)


class SourceSummaryResult(_Model):
    """Generated navigation aid. An unavailable guide has no invented body."""

    source_id: str
    source_version: str
    status: Literal["available", "unavailable"]
    generated: Literal[True] = True
    prompt_version: str
    text: str | None = None
    topics: list[str] = Field(default_factory=list)
    topics_origin: Literal["source_metadata"] = "source_metadata"
    references: list[Citation] = Field(default_factory=list)
    reason: str | None = None
    model: str | None = None


class StreamMeta(_Model):
    """First stream event: what was retrieved (before any answer text)."""

    type: Literal["meta"] = "meta"
    result: SearchResult
    mode: Literal["loose", "standard", "strict"] = "loose"


class StreamToken(_Model):
    type: Literal["token"] = "token"
    text: str


class StreamStatus(_Model):
    """Stream progress: STANDARD tokens are provisional; verification is
    running. The final payload is always `done`."""

    type: Literal["status"] = "status"
    phase: Literal["provisional", "verifying"]


class StreamVerified(_Model):
    """A verified STRICT segment; only this text may be shown as verified."""

    type: Literal["verified_segment"] = "verified_segment"
    text: str


class StreamCitation(_Model):
    """A citation whose marker just completed in the token stream."""

    type: Literal["citation"] = "citation"
    citation: Citation


class StreamDone(_Model):
    """Last stream event: the full answer, same shape as ask()."""

    type: Literal["done"] = "done"
    result: AskResult


StreamEvent = StreamMeta | StreamToken | StreamStatus | StreamVerified | StreamCitation | StreamDone


class DomainInfo(_Model):
    id: str
    title: dict[str, str]
    version: str
    query_languages: list[str]
    grounding: str
    # JSON Schema of the domain's per-request settings and its licence
    # notice per UI language (D1.6); {} when the domain declares none.
    settings_schema: dict[str, Any] = Field(default_factory=dict)
    disclaimer: dict[str, str] = Field(default_factory=dict)
    glossary_version: str | None = None


class AuthorityResult(_Model):
    decision: AuthorityDecision
    hits: list[Hit] = Field(default_factory=list)
    build_id: str | None = None
    claims: tuple[AuthorityClaim, ...] = ()


class TermInfo(_Model):
    id: str
    labels: dict[str, str]
    description: str
    source: str
    glossary_version: str


class IngestRequest(_Model):
    """One upload into a notebook. The bytes travel beside the request
    (RagEngine.ingest), never inside a DTO."""

    # Uploads always belong to a notebook: the shared library is built
    # by `basilisk index`, never by a request.
    notebook: str = Field(pattern=NOTEBOOK_ID_PATTERN)
    domain: str | None = None  # None -> BASILISK_DOMAIN or the only domain
    title: str | None = Field(default=None, max_length=255)  # e.g. file name
    allow_scanned: bool = False
    ruleset: RulesetRef | None = None
    format: DocumentFormat = "pdf"


class DocumentInfo(_Model):
    """A source in a notebook. `doc_id` is what SearchRequest.sources and
    citations (`source_id`) name."""

    doc_id: str
    notebook: str
    domain: str | None
    title: str
    sha256: str
    pages: int | None
    chunks: int
    lang: str
    # PARTLY_SCANNED, FEW_TEXT_PAGES (ingest.IngestResult).
    warnings: list[str] = Field(default_factory=list)
    # False: the same bytes were already in the notebook (nothing done).
    created: bool = True
    # Provenance (P02.M01.S01.T01): None/absent for old manifests.
    source_version: str | None = None
    parser_version: str | None = None
    chunker_version: str | None = None
    edition: str | None = None
    content_revision: str | None = None
    rules_pack_version: str | None = None
    format: DocumentFormat = "pdf"
    # OCR provenance (P02.M02.S02.T02): 0 for old manifests.
    ocr_pages: int = 0
    ocr_low_quality_pages: int = 0
    acl_scope: str | None = None


class PublicCorpusInfo(_Model):
    source_id: str
    namespace: str
    spec: PublicCorpusSpec
    chunks: int
    created: bool = False


class CitationLookupRequest(_Model):
    chunk_id: str = Field(min_length=1, max_length=512)
    source_id: str = Field(min_length=1, max_length=128)
    source_version: str = Field(min_length=1, max_length=128)


# Progress of RagEngine.ingest, in order.
IngestStage = Literal["parsing", "embedding", "ready"]


class Status(_Model):
    core_version: str
    data_dir: str
    index_ready: bool
    index_chunks: int | None
    embedding_model: str
    domains: list[str]


class WarmupReport(_Model):
    """What `RagEngine.warmup()` loaded. A False field is not an error:
    that stage falls back at query time (raw query, vector-only)."""

    index_ready: bool
    encoder: bool
    bm25: bool
    translation: dict[str, bool]  # "src->tgt" -> model usable
    seconds: float
    # Query language detection works; False means every query searches
    # with the raw text only (no translation fan-out).
    language: bool = True


# ----------------------------------------------------------------- ports
@dataclass(frozen=True)
class Ports:
    """Swappable dependencies (tests, alternative backends) — kept apart
    from request DTOs. None = production behavior."""

    fanout_fn: Callable[..., list[dict[str, Any]]] | None = None
    detect_fn: Callable[[str], dict[str, Any]] | None = None
    gate_fn: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]] | None = None
    kept_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None
    translator: Any | None = None
    lang_map: dict[str, str] | None = None
    query_lang_detect_fn: Callable[[str], str | None] | None = None
    # Follow-up rewrite (query, history, provider) -> search text.
    rewrite_fn: Callable[..., str] | None = None
    # Jev decision trail (basilisk.decisions); None = record nothing.
    decision_sink: Any | None = None
    # Trusted catalogue/approval metadata, supplied by the calling backend.
    # Separate from request DTOs and parsed book content. No provider = UNKNOWN.
    authority_provider: (
        Callable[[AuthorityRequest, ExecutionContext], Iterable[AuthorityClaim]] | None
    ) = None
    # The backend authenticates the owner and grants this read separately.
    # A normal corpus grant alone must never unlock quarantined text.
    screening_review_authorizer: (
        Callable[[ScreeningReviewRequest, ExecutionContext], bool] | None
    ) = None
    public_publication_authorizer: Callable[[PublicCorpusSpec, ExecutionContext], bool] | None = (
        None
    )
    # Live service-owned role/ACL/tombstone lookup, not a cached user decision.
    # Queued jobs require this port and a pre-queue SourceLease.
    access_authorizer: Callable[[AccessRequest, ExecutionContext], bool] | None = None
    evidence_policy_provider: Callable[[ExecutionContext], EvidenceFilter] | None = None
    source_metadata_provider: Callable[[str, ExecutionContext], SourceMetadata] | None = None
    passage_gate: PassageGate | None = None
    gate_policy: GatePolicy = field(default_factory=GatePolicy)
    rerank_provider: RerankProvider | None = None
    rerank_policy: RerankPolicy = field(default_factory=RerankPolicy)
    query_planner: QueryPlanner | None = None
    decomposition_policy: DecompositionPolicy = field(default_factory=DecompositionPolicy)
    # T04: ready-answer cache (off unless a backend injects one). Never the
    # provider's prompt cache: a hit skips generation and records no tokens.
    answer_cache: KeyedCache[str, Any] | None = None
    # T04: remove private shadow-eval artifacts for a deleted/revoked source.
    # Called before the source is removed, so a failure leaves the source in
    # place and the deletion can be retried.
    shadow_artifact_deleter: Callable[[str], int] | None = None


def _domain_ref(domain: str | None) -> DomainRef:
    """API domain -> pipeline filter; unknown id -> UnknownDomainError."""
    if domain is None:
        return ONLY_DOMAIN
    if domain.strip().lower() == "all":
        return None
    try:
        return get_adapter(domain.strip()).id
    except ValueError as e:
        raise UnknownDomainError(str(e)) from None


def _domain_id(domain: str | None) -> str | None:
    """Validated domain id (None = all); UnknownDomainError otherwise."""
    try:
        return domain_filter(_domain_ref(domain))
    except UnknownDomainError:
        raise
    except ValueError as e:  # ambiguous default domain
        raise UnknownDomainError(str(e)) from None


def _turns(req: SearchRequest) -> tuple[Turn, ...]:
    """The request's history as pipeline turns (search has none). Pure."""
    return tuple(Turn(t.role, t.text) for t in getattr(req, "history", ()))


def _citation(c: citations.Citation) -> Citation:
    return Citation(
        marker=c.marker,
        chunk_id=c.chunk_id,
        source_id=c.source_id,
        title=c.title,
        page_label=c.page_label,
        section=c.section,
        quote=c.quote,
        bbox=c.bbox,
        page_index=c.page_index,
        section_path=c.section_path,
        source_version=c.source_version,
        parser_version=c.parser_version,
        chunker_version=c.chunker_version,
        language=c.language,
        edition=c.edition,
        system=c.system,
        content_revision=c.content_revision,
        rules_pack_version=c.rules_pack_version,
        bbox_convention=c.bbox_convention,
        acl_scope=c.acl_scope,
        line_start=c.line_start,
        line_end=c.line_end,
        locator=c.locator,
        ocr=c.ocr,
        ocr_engine=c.ocr_engine,
        ocr_engine_version=c.ocr_engine_version,
        ocr_confidence=c.ocr_confidence,
        ocr_quality=c.ocr_quality,
        ocr_lang=c.ocr_lang,
    )


def _notices(resolved: list[Citation]) -> list[CitationNotice]:
    """One OCR warning per cited low-quality passage. Pure."""
    return [
        CitationNotice(
            code="OCR_LOW_QUALITY",
            source_id=c.source_id,
            page_label=c.page_label,
            chunk_id=c.chunk_id,
            message=(
                f"Page {c.page_label} of {c.title} was recognized by OCR; text may contain errors."
            ),
        )
        for c in resolved
        if c.ocr_quality == "low"
    ]


def _answer_checks(answer: str, used: list[dict[str, Any]]) -> dict[str, Any]:
    found, invalid = citations.resolve(answer, used)
    resolved = [_citation(c) for c in found]
    return {
        "citations": resolved,
        "invalid_citations": invalid,
        "not_found": citations.says_not_found(answer),
        "notices": _notices(resolved),
    }


_MODE_ORDER = {"loose": 0, "standard": 1, "strict": 2}


def _effective_mode(requested: str | None, domain: GroundingPolicy) -> GroundingPolicy:
    """A request may strengthen the domain's mode, never weaken it. Pure."""
    if requested is None:
        return domain
    mode = GroundingPolicy(requested)
    return mode if _MODE_ORDER[mode.value] >= _MODE_ORDER[domain.value] else domain


def _verification(
    answer: str,
    used: list[dict[str, Any]],
    provider: LLMProvider | None,
    verifier: LLMProvider | None,
    mode: GroundingPolicy,
    explicit: bool,
) -> VerificationResult | None:
    """Claim support for an explicit non-LOOSE mode. Never raises: an
    unavailable verifier is a result the mode decides how to publish."""
    if not explicit or mode is GroundingPolicy.LOOSE:
        return None
    checker = verifier or provider
    if checker is None:
        return VerificationResult(status="unavailable", reason="no verifier")
    return verify_claims(answer, used, checker, mode=mode)


def _publish_mode(
    answer: str,
    used: list[dict[str, Any]],
    mode: GroundingPolicy,
    verification: VerificationResult | None,
    answer_lang: str | None,
) -> dict[str, Any]:
    """The answer the mode allows to publish. Pure."""
    if mode is GroundingPolicy.LOOSE or verification is None:
        return {"answer": answer, **_answer_checks(answer, used), "verification": verification}
    if mode is GroundingPolicy.STANDARD:
        checks = _answer_checks(answer, used)
        if verification.status == "unavailable":
            return {"answer": answer, **checks, "verification": verification}
        if not checks["citations"] or checks["invalid_citations"]:
            final = refusal(answer_lang)
            return {
                "answer": final,
                **_answer_checks(final, used),
                "verification": verification.model_copy(update={"status": "refused"}),
                "abstained": True,
            }
        return {"answer": answer, **checks, "verification": verification}
    if verification.status in ("unavailable", "refused") or not any(
        claim.status == "supported" for claim in verification.claims
    ):
        final = refusal(answer_lang)
        return {
            "answer": final,
            **_answer_checks(final, used),
            "verification": verification,
            "abstained": True,
        }
    final, invalidated = publish_strict(answer, verification.claims)
    if not final:
        final = refusal(answer_lang)
    return {
        "answer": final,
        **_answer_checks(final, used),
        "verification": verification.model_copy(update={"invalidated_claims": invalidated}),
        "abstained": not final,
    }


def _plain(value: Any) -> Any:
    """Read-only mappings (adapter values) as plain JSON-ready data. Pure."""
    from collections.abc import Mapping

    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _used_name(provider: Any, req: AskRequest) -> str:
    """The provider that answered; an injected fake may not say (T02)."""
    name = getattr(provider, "used_provider", None)
    return name if isinstance(name, str) else req.provider


def _index_version() -> str:
    """The live index build, so a rebuild invalidates the answer cache."""
    try:
        from .retrieve import open_index

        return open_index().version
    except Exception:  # no index (tests, CLI before indexing)
        return "no-index"


def answer_cache_key(
    req: AskRequest,
    context: ExecutionContext,
    *,
    provider: str,
    model: str | None,
    prompt_version: str,
    answer_lang: object,
) -> str:
    """Identity of a ready answer (T04): scope/ACL/corpus (the context
    fingerprint), index build, ruleset/edition/Canon, prompt, model,
    locale, the request's retrieval flags and the conversation. Pure."""
    ruleset = None if req.ruleset is None else req.ruleset.model_dump(mode="json")
    evidence = None if req.evidence_filter is None else req.evidence_filter.model_dump(mode="json")
    parts = {
        "scope": context.fingerprint(),
        "index": _index_version(),
        "ruleset": ruleset,
        "evidence": evidence,
        "prompt": prompt_version,
        "provider": provider,
        "model": model,
        "locale": answer_lang,
        "query": req.query,
        "k": req.k,
        "gate_k": req.gate_k,
        "sources": sorted(req.sources or ()),
        "flags": [req.use_intent, req.vector_only, req.per_source, req.use_gate, req.content_only],
        "history": [{"role": t.role, "text": t.text} for t in _turns(req)],
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _cache_hit(result: AskResult, request_id: str | None) -> AskResult:
    """A ready answer: no provider call, no token usage, a cache marker."""
    diag = result.diagnostics
    if diag is not None:
        diag = diag.model_copy(update={"cache": "hit", "usage": None, "request_id": request_id})
    return result.model_copy(update={"provider": "cache", "model": "cache", "diagnostics": diag})


def _route(req: AskRequest) -> str | None:
    """The route the backend allowed (T02); None for a direct call."""
    return None if req.policy is None else req.policy.route


def _attempts(attempts: list[Attempt], request_id: str | None) -> list[ProviderAttempt]:
    """Provider attempts, each linked to the call's request id (T02)."""
    return [
        ProviderAttempt(
            provider=a.provider,
            model=a.model,
            outcome=a.outcome,
            error=a.error,
            request_id=request_id,
        )
        for a in attempts
    ]


def _token_usage(reported: list[Usage]) -> TokenUsage | None:
    """The provider's last usage report (streams report a running total)."""
    if not reported:
        return None
    u = reported[-1]
    return TokenUsage(
        model=u.model,
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cached_input_tokens=u.cached_input_tokens,
        extra=dict(u.extra),
        source=u.source,
    )


def _current_manifest(
    doc: Any,
    ruleset: RulesetRef | None = None,
    format: DocumentFormat = "pdf",
    metadata: SourceMetadata | None = None,
) -> bool:
    """Whether a stored document was made by today's default parser and
    chunker (a version unknown on an old document counts as current)."""
    from .ingest import CHUNK_OVERLAP, CHUNK_SIZE, PARSER_VERSION, chunker_version
    from .parsers import TEXT_CHUNKER_VERSION, parser_version

    current = (
        (PARSER_VERSION, chunker_version(CHUNK_SIZE, CHUNK_OVERLAP))
        if format == "pdf"
        else (parser_version(format), TEXT_CHUNKER_VERSION)
    )
    stored = (getattr(doc, "parser_version", None), getattr(doc, "chunker_version", None))
    if ruleset is not None and any(
        getattr(doc, key, None) != value
        for key, value in ruleset.model_dump(exclude={"system"}).items()
    ):
        return False
    if metadata is not None and any(
        getattr(doc, key, None) != value for key, value in metadata.index_fields().items()
    ):
        return False
    return all(old is None or old == new for old, new in zip(stored, current, strict=True))


def _doc_id(notebook: str, sha256: str, workspace: str | None = None) -> str:
    """Upload doc id: the same bytes in the same notebook keep one id; in
    another notebook they get another (ids are unique index-wide). Pure."""
    identity = f"{notebook}\x1f{sha256}"
    if workspace is not None:
        identity = f"{workspace}\x1f{identity}"
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return f"doc-{digest[:20]}"


def _document_info(d: Any) -> DocumentInfo:
    return DocumentInfo(
        doc_id=d.doc_id,
        notebook=d.notebook,
        domain=d.domain,
        title=d.title or d.doc_id,
        sha256=d.sha256,
        pages=d.pages,
        chunks=d.chunks,
        lang=d.lang,
        warnings=list(d.warnings),
        created=d.created,
        source_version=getattr(d, "source_version", None) or d.sha256,
        parser_version=getattr(d, "parser_version", None),
        chunker_version=getattr(d, "chunker_version", None),
        edition=getattr(d, "edition", None),
        content_revision=getattr(d, "content_revision", None),
        rules_pack_version=getattr(d, "rules_pack_version", None),
        format=getattr(d, "format", "pdf"),
        ocr_pages=getattr(d, "ocr_pages", 0),
        ocr_low_quality_pages=getattr(d, "ocr_low_quality_pages", 0),
        acl_scope=("library" if d.notebook is None else f"notebook:{d.notebook}"),
    )


def _document_metadata(d: Any) -> dict[str, Any]:
    """Pure. The same policy facts for catalogue and chunk reads."""
    return {
        "sourcebook": d.doc_id,
        "notebook": d.notebook,
        "workspace": d.workspace,
        "access_revision": d.access_revision,
        "source_version": d.source_version,
        "system": d.domain,
        "edition": d.edition,
        "content_revision": d.content_revision,
        "rules_pack_version": d.rules_pack_version,
        "visibility": d.visibility,
        "valid_from": d.valid_from,
        "valid_until": d.valid_until,
    }


# ----------------------------------------------- execution context (P01)
Scoped = TypeVar("Scoped", bound=SearchRequest | BriefRequest)


def _context(context: object) -> ExecutionContext:
    """The call's context, or TypeError: a scope is never implied."""
    if not isinstance(context, ExecutionContext):
        raise TypeError(f"context must be an ExecutionContext, got {type(context).__name__}")
    return context


def _narrow(requested: list[str] | None, granted: tuple[str, ...] | None) -> list[str] | None:
    """Sources a call reads: a request can narrow its grant, never widen
    it. None = all of the corpus, [] = nothing. Pure."""
    if granted is None:
        return requested
    if requested is None:
        return list(granted)
    return [s for s in requested if s in granted]


def _scoped(req: Scoped, context: ExecutionContext) -> Scoped:
    """`req` confined to the context's corpus and budget, or ScopeError."""
    corpus, budget = context.corpus, context.budget
    if req.notebook != corpus.notebook:
        raise ScopeError(
            f"request notebook {req.notebook!r} is outside the authorized "
            f"{corpus.kind} corpus {corpus.notebook!r}"
        )
    update: dict[str, Any] = {"sources": _narrow(req.sources, corpus.sources)}
    for name in ("k", "gate_k", "max_passages"):
        value = getattr(req, name, None)
        if value is None or value <= budget.max_k:
            continue
        if name in req.model_fields_set:
            raise ScopeError(f"{name}={value} exceeds the budget max_k={budget.max_k}")
        update[name] = budget.max_k  # a default the caller never asked for
    return cast(Scoped, req.model_copy(update=update))


def _notebook_of(context: ExecutionContext) -> str:
    """The one notebook a document call may touch."""
    notebook = _context(context).corpus.notebook
    if notebook is None:
        raise ScopeError("document calls need a notebook corpus, not the library")
    return notebook


def _private_workspace(context: ExecutionContext) -> str | None:
    """Local legacy notebooks keep their addresses; tenant uploads never share."""
    return None if context.workspace == "local" else context.workspace


def _token(cancel: CancelToken | None, context: ExecutionContext) -> CancelToken | None:
    """The caller's token bounded by the budget's deadline: the earlier
    deadline wins and cancelling the caller's token still stops the call."""
    deadline = context.budget.deadline_s
    if deadline is None:
        return cancel
    return CancelToken(deadline, parent=cancel)


def _redact(text: str, credentials: Credentials | None) -> str:
    """`text` without any key value, plain or URL-encoded: provider SDK
    errors can echo a request URL or header with the key in it. Only keys
    of `credentials` are known here (not one baked into an injected
    provider). Pure."""
    if credentials is None:
        return text
    for name in ENV_NAMES:
        value = getattr(credentials, name)
        if value:
            for form in {value, quote(value, safe="")}:
                text = text.replace(form, "[redacted]")
    return text


def _failure(
    cls: type[BasiliskError], e: Exception, credentials: Credentials | None
) -> BasiliskError:
    """`cls` with the redacted message of `e` — raise it AFTER the except
    block, so Python does not attach `e` as its context. When `e` showed a
    key nothing links back to it (no cause, no context, `e`'s frames
    dropped): tools that walk the chain or capture frame locals (Sentry)
    cannot find the key either. Otherwise `e` stays the cause."""
    raw = f"{type(e).__name__}: {e}"
    error = cls(_redact(raw, credentials))
    if str(error) == raw:
        error.__cause__ = e
    else:
        e.__traceback__ = None
    error.__suppress_context__ = True
    return error


@contextlib.contextmanager
def _ingest_errors() -> Iterator[None]:
    """Core failures of ingest/delete -> facade error codes."""
    from .ingest import EmptyDocumentError as NoText
    from .ingest import ScannedPdfError, UnsupportedFormatError
    from .ocr import OcrBudgetExceeded

    try:
        yield
    except BasiliskError:
        raise
    except SourceRevokedError:
        raise AccessRevokedError("source access changed") from None
    except OperationCancelled as e:
        raise _stopped(e) from None
    except UnsupportedFormatError as e:
        raise UnsupportedDocumentError(str(e)) from None
    except ScannedPdfError as e:
        raise ScannedDocumentError(str(e)) from None
    except OcrBudgetExceeded as e:
        raise OcrBudgetError(str(e)) from None
    except NoText as e:
        raise EmptyDocumentError(str(e)) from None
    except IndexFormatError as e:
        raise IndexNotReadyError(str(e)) from None
    except Exception as e:
        raise IngestError(f"{type(e).__name__}: {e}") from e


def _hit(h: dict[str, Any]) -> Hit:
    meta = h.get("metadata") or {}
    page = meta.get("page", h.get("page"))
    return Hit(
        id=h.get("id"),
        text=h.get("text") or "",
        source=meta.get("sourcebook"),
        page=int(page) if page is not None else None,
        page_type=meta.get("page_type"),
        lang=meta.get("lang"),
        system=meta.get("system"),
        edition=meta.get("edition"),
        content_revision=meta.get("content_revision"),
        rules_pack_version=meta.get("rules_pack_version"),
        line_start=meta.get("line_start"),
        line_end=meta.get("line_end"),
        locator=meta.get("locator"),
        ocr=bool(meta.get("ocr", False)),
        ocr_engine=meta.get("ocr_engine"),
        ocr_engine_version=meta.get("ocr_engine_version"),
        ocr_confidence=meta.get("ocr_confidence"),
        ocr_quality=meta.get("ocr_quality"),
        ocr_lang=meta.get("ocr_lang"),
        score=float(h.get("score") or 0.0),
    )


class RagEngine:
    """Entry point for CLIs and the server: search, ask, documents,
    domains, status."""

    def __init__(self, settings: Settings | None = None, ports: Ports | None = None) -> None:
        if settings is not None:
            configure(settings)
        self._ports = ports or Ports()
        if self._ports.answer_cache is None:
            current = get_settings()
            if current.answer_cache:
                self._ports = replace(
                    self._ports, answer_cache=KeyedCache(maxsize=current.answer_cache_size)
                )
        self._decomposition_owner = str(uuid4())
        self._source_guides: KeyedCache[str, SourceSummaryResult] = KeyedCache(maxsize=32)

    def _delete_shadow_artifacts(self, source_id: str) -> None:
        """Privacy cleanup before a source disappears; no-op when unset."""
        deleter = self._ports.shadow_artifact_deleter
        if deleter is None:
            return
        removed = deleter(source_id)
        if type(removed) is not int or removed < 0:
            raise TypeError("shadow_artifact_deleter must return a non-negative int")

    def _filters(
        self, context: ExecutionContext, requested: EvidenceFilter | None = None
    ) -> tuple[EvidenceFilter, ...]:
        provider = self._ports.evidence_policy_provider
        filters = []
        if provider is not None:
            try:
                policy = provider(context)
                if not isinstance(policy, EvidenceFilter):
                    raise TypeError("untyped evidence policy")
                filters.append(policy)
            except OperationCancelled as exc:
                raise _stopped(exc) from None
            except Exception as exc:
                log.warning("evidence policy unavailable (%s)", type(exc).__name__)
                raise EvidencePolicyError("evidence policy is unavailable") from None
        if requested is not None:
            filters.append(requested)
        return tuple(filters)

    def _source_metadata(self, source_id: str, context: ExecutionContext) -> SourceMetadata | None:
        provider = self._ports.source_metadata_provider
        if provider is None:
            return None
        try:
            metadata = provider(source_id, context)
            if not isinstance(metadata, SourceMetadata):
                raise TypeError("untyped source metadata")
            return metadata
        except OperationCancelled as exc:
            raise _stopped(exc) from None
        except Exception as exc:
            log.warning("source metadata unavailable (%s)", type(exc).__name__)
            raise EvidencePolicyError("source metadata is unavailable") from None

    def _check_access(
        self,
        context: ExecutionContext,
        action: Literal["read", "ingest", "export", "revoke"],
        *,
        sources: Iterable[str] = (),
        hits: list[dict[str, Any]] | None = None,
        require_authorizer: bool = False,
    ) -> None:
        """Revalidate before external generation, publication and disclosure.

        Synchronous legacy callers supply an already authorized corpus. Jobs
        additionally require the backend's live ACL port. No cached allow
        result is introduced; backend exceptions fail closed without details.
        """

        def running() -> None:
            try:
                check_cancel("access")
            except OperationCancelled as exc:
                raise _stopped(exc) from None

        running()
        requested = set(sources)
        policies = (
            self._filters(context) if hits is not None and action in ("read", "export") else ()
        )
        if any(not all(f.matches(h.get("metadata") or {}) for f in policies) for h in hits or []):
            raise AccessRevokedError("source no longer matches the evidence policy")
        ids = set(requested)
        ids.update(
            str((h.get("metadata") or {}).get("sourcebook"))
            for h in hits or []
            if (h.get("metadata") or {}).get("sourcebook")
        )
        if context.corpus.sources is not None and not ids.issubset(context.corpus.sources):
            raise AccessRevokedError("source is outside the current grant")
        if any(
            not within_corpus(
                h.get("metadata") or {},
                notebook=context.corpus.notebook,
                workspace=context.workspace,
                sources=context.corpus.sources,
            )
            for h in hits or []
        ):
            raise AccessRevokedError("evidence is outside the current corpus")
        authorize = self._ports.access_authorizer
        if authorize is None:
            if require_authorizer or context.trace.job_id is not None:
                raise AccessRevokedError("live job authorization is unavailable")
        else:
            ordered = sorted(ids)
            batches = [tuple(ordered[i : i + 512]) for i in range(0, len(ordered), 512)] or [()]
            for batch in batches:
                allowed = False
                try:
                    allowed = (
                        authorize(AccessRequest(action=action, sources=batch), context) is True
                    )
                except OperationCancelled as exc:
                    raise _stopped(exc) from None
                except Exception as exc:
                    log.warning("live source access denied (%s)", type(exc).__name__)
                running()
                if not allowed:
                    raise AccessRevokedError("source access is no longer authorized")
        try:
            state = lifecycle.read_state()
            if any(not lifecycle.visible(h.get("metadata") or {}, state) for h in hits or []):
                raise AccessRevokedError("source access changed")
        except SourceRevokedError:
            raise AccessRevokedError("source access state is unavailable") from None

    def prepare_ingest(
        self, req: IngestRequest, content: bytes, *, context: ExecutionContext
    ) -> SourceLease:
        """Prepare before queueing; persist this lease with the job payload."""
        if req.notebook != _notebook_of(context):
            raise ScopeError("ingest lease notebook is outside the authorized corpus")
        sha = hashlib.sha256(content).hexdigest()
        source_id = _doc_id(req.notebook, sha, _private_workspace(context))
        self._check_access(context, "ingest", sources=(source_id,))
        try:
            revision = lifecycle.revision(source_id, req.notebook, _private_workspace(context))
        except SourceRevokedError:
            raise AccessRevokedError("source access state is unavailable") from None
        return SourceLease(
            source_id=source_id,
            source_version=sha,
            scope_fingerprint=context.fingerprint(),
            revision=revision,
            purpose="ingest",
            storage_workspace=_private_workspace(context),
        )

    def _check_lease(
        self, lease: SourceLease, context: ExecutionContext, *, purpose: Literal["ingest", "derive"]
    ) -> None:
        if lease.purpose != purpose or lease.scope_fingerprint != context.fingerprint():
            raise AccessRevokedError("work lease is outside the current scope")
        expected_workspace = (
            _private_workspace(context) if context.corpus.notebook is not None else None
        )
        if lease.storage_workspace not in (None, expected_workspace) or (
            purpose == "ingest" and lease.storage_workspace != expected_workspace
        ):
            raise AccessRevokedError("work lease storage is outside the current scope")
        try:
            lifecycle.require_revision(
                lease.source_id, context.corpus.notebook, lease.storage_workspace, lease.revision
            )
        except SourceRevokedError:
            raise AccessRevokedError("work lease was invalidated") from None

    def list_domains(self) -> list[DomainInfo]:
        return [
            DomainInfo(
                id=a.id,
                title=dict(a.title),
                version=a.version,
                query_languages=list(a.query_languages),
                grounding=a.grounding.value,
                settings_schema=_plain(a.settings_schema),
                disclaimer=dict(a.disclaimer),
                glossary_version=a.glossary.version if a.glossary else None,
            )
            for a in list_adapters()
        ]

    def explain_term(self, term: str, *, domain: str | None = None) -> TermInfo | None:
        """Public domain vocabulary only; no corpus read or generated rules."""
        glossary = resolve_adapter(domain).glossary
        entry = glossary.explain(term) if glossary else None
        return (
            TermInfo(
                id=entry.id,
                labels=entry.labels,
                description=entry.description,
                source=entry.source,
                glossary_version=glossary.version,
            )
            if glossary and entry
            else None
        )

    def resolve_authority(
        self,
        request: AuthorityRequest,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
    ) -> AuthorityResult:
        """Resolve verified evidence, inside the caller's authorized corpus.

        No generation or semantic guessing. Approval comes only from the
        trusted provider, bound to exact source/chunk versions in one pinned
        build. General search/ask remain document RAG, not authority verdicts.
        """
        context = _context(context)
        scope = (
            "library" if context.corpus.kind == "library" else f"notebook:{context.corpus.notebook}"
        )
        if request.scope != scope:
            raise ScopeError("authority scope is outside the authorized corpus")
        _domain_id(request.ruleset.system)
        strict = get_adapter(request.ruleset.system).grounding is GroundingPolicy.STRICT
        token = _token(cancel, context)

        def result(
            claims: list[AuthorityClaim],
            *,
            reason: str | None = None,
            build: str | None = None,
            hits: list[dict[str, Any]] | None = None,
        ) -> AuthorityResult:
            self._check_access(context, "read", hits=hits)
            decision = resolve_authority(request, claims)
            if reason:
                decision = decision.model_copy(
                    update={
                        "status": "UNKNOWN",
                        "reason": reason,
                        "rule_value": None,
                        "selected_ids": (),
                        "contender_ids": (),
                    }
                )
            fingerprint = hashlib.sha256(
                json.dumps([decision.fingerprint, context.fingerprint(), build, reason]).encode()
            ).hexdigest()
            return AuthorityResult(
                decision=decision.model_copy(update={"fingerprint": fingerprint}),
                build_id=build,
                claims=tuple(c for c in claims if c.id in decision.contender_ids),
                hits=[_hit(h) for h in hits or []],
            )

        with (
            cancel_scope(token),
            workspace_scope(context.workspace),
            evidence_scope(self._filters(context)),
        ):
            try:
                check_cancel("authority")
                provider = self._ports.authority_provider
                if provider is None:
                    return result([], reason="authority_provider_unavailable")
                try:
                    claims = list(islice(provider(request, context), MAX_CLAIMS + 1))
                    if any(not isinstance(c, AuthorityClaim) for c in claims):
                        raise TypeError("authority provider returned untyped metadata")
                except OperationCancelled:
                    raise
                except Exception as exc:
                    check_cancel("authority")
                    log.warning("authority provider failed (%s)", type(exc).__name__)
                    return result([], reason="authority_provider_unavailable")
                check_cancel("authority")
                if len(claims) > MAX_CLAIMS:
                    return result([], reason="authority_capacity")
                claims = [
                    c
                    for c in claims
                    if c.workspace == context.workspace
                    and c.notebook == context.corpus.notebook
                    and c.scope == request.scope
                    and c.target_rule == request.target_rule
                    and c.confirmation_id is not None
                    and c.kind != "note"
                    and request.ruleset.matches(c.ruleset.model_dump())
                ]
                if not claims or context.corpus.sources == ():
                    return result([])
                store = open_index().select_ruleset(request.ruleset)
                mask = store.mask(
                    notebook=context.corpus.notebook,
                    system=request.ruleset.system,
                    sourcebooks=context.corpus.sources,
                    content_only=False,
                )
                rows = {row.id: row for row, keep in zip(store.rows, mask, strict=True) if keep}
                verified = []
                for claim in claims:
                    check_cancel("authority")
                    if all(
                        id in rows
                        and rows[id].metadata.get("sourcebook") == claim.source_id
                        and rows[id].metadata.get("source_version") == claim.source_version
                        and claim.ruleset.matches(rows[id].metadata)
                        and (
                            not strict
                            or inspect_hit(
                                {"text": rows[id].text, "metadata": rows[id].metadata}
                            ).status
                            != "suspicious"
                        )
                        for id in claim.chunk_ids
                    ):
                        verified.append(claim)
                decision = resolve_authority(request, verified)
                ids = {id for c in verified if c.id in decision.contender_ids for id in c.chunk_ids}
                if len(ids) > context.budget.max_k:
                    return result(verified, reason="authority_evidence_budget", build=store.version)
                hits = [
                    {"id": id, "text": rows[id].text, "metadata": rows[id].metadata, "score": 1.0}
                    for id in sorted(ids)
                ]
                return result(verified, build=store.version, hits=hits)
            except OperationCancelled as exc:
                raise _stopped(exc) from None
            except BasiliskError:
                raise
            except Exception as exc:
                try:
                    check_cancel("authority")
                except OperationCancelled as stopped:
                    raise _stopped(stopped) from None
                if isinstance(exc, IndexFormatError):
                    raise IndexNotReadyError(str(exc)) from None
                log.warning("authority evidence failed (%s)", type(exc).__name__)
                raise RetrievalError("authority evidence could not be read") from None

    def review_screening(
        self,
        request: ScreeningReviewRequest,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
    ) -> ScreeningReviewResult:
        """Read flagged notebook evidence only, with a trusted owner grant.

        Core has no user roles. The authorizer must verify current ownership
        and workspace membership in the calling service. It is never taken
        from document prose or request booleans. This is read-only: inspection
        cannot clear a signal, change policy, or grant generation/tool rights.
        """
        notebook = _notebook_of(context)
        granted = context.corpus.sources
        if granted is not None and request.source_id not in granted:
            raise ScopeError("screening source is outside the authorized corpus")
        token = _token(cancel, context)
        with (
            cancel_scope(token),
            workspace_scope(context.workspace),
            evidence_scope(self._filters(context)),
        ):
            try:
                check_cancel("screening_review")
                authorize = self._ports.screening_review_authorizer
                allowed = False
                if authorize is not None:
                    try:
                        allowed = authorize(request, context) is True
                    except OperationCancelled:
                        raise
                    except Exception as exc:
                        log.warning("screening review denied (%s)", type(exc).__name__)
                check_cancel("screening_review")
                if not allowed:
                    raise ReviewDeniedError("owner screening review is not authorized")
                self._check_access(context, "read", sources=(request.source_id,))
                store = open_index()
                if request.build_id is not None and request.build_id != store.version:
                    raise RetrievalError("screening build changed; restart the review")
                mask = store.mask(
                    notebook=notebook,
                    system=None,
                    sourcebooks=[request.source_id],
                    content_only=False,
                )
                rows = sorted(
                    (r for r, keep in zip(store.rows, mask, strict=True) if keep),
                    key=lambda row: row.id,
                )
                hits: list[ScreeningReviewHit] = []
                evidence: list[dict[str, Any]] = []
                next_after = None
                for row in rows:
                    check_cancel("screening_review")
                    if request.after_chunk_id is not None and row.id <= request.after_chunk_id:
                        continue
                    hit = {"id": row.id, "text": row.text, "metadata": row.metadata, "score": 0.0}
                    if inspect_hit(hit).status != "suspicious":
                        continue
                    if len(hits) == context.budget.max_k:
                        next_after = hits[-1].id
                        break
                    hits.append(
                        ScreeningReviewHit(
                            **_hit(hit).model_dump(),
                            screening=inspect_hit(hit),
                            source_version=row.metadata.get("source_version"),
                        )
                    )
                    evidence.append(hit)
                check_cancel("screening_review")
                try:
                    still_allowed = authorize is not None and authorize(request, context) is True
                except OperationCancelled:
                    raise
                except Exception:
                    still_allowed = False
                check_cancel("screening_review")
                if not still_allowed:
                    raise ReviewDeniedError("owner screening review is no longer authorized")
                self._check_access(context, "read", hits=evidence)
                return ScreeningReviewResult(
                    source_id=request.source_id,
                    build_id=store.version,
                    hits=hits,
                    next_after_chunk_id=next_after,
                )
            except OperationCancelled as exc:
                raise _stopped(exc) from None
            except BasiliskError:
                raise
            except Exception as exc:
                try:
                    check_cancel("screening_review")
                except OperationCancelled as stopped:
                    raise _stopped(stopped) from None
                if isinstance(exc, IndexFormatError):
                    raise IndexNotReadyError(str(exc)) from None
                log.warning("screening evidence failed (%s)", type(exc).__name__)
                raise RetrievalError("screening evidence could not be read") from None

    def status(self) -> Status:
        s = get_settings()
        chunks = None
        try:
            meta = json.loads(s.meta_path.read_text(encoding="utf-8"))
            chunks = int(meta["count"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return Status(
            core_version=__version__,
            data_dir=str(s.data_dir),
            index_ready=chunks is not None,
            index_chunks=chunks,
            embedding_model=s.embedding_model,
            domains=[a.id for a in list_adapters()],
        )

    def warmup(self) -> WarmupReport:
        """Load the slow per-process state before the first query: the
        encoder, the default BM25 pool and the MarianMT pairs the index
        languages need. Never raises — a failed stage is reported False
        and degrades at query time, as the pipeline already guarantees.
        Safe to call from several threads (loaders are single-flight)."""
        from .index import ensure_translation_packs, load_encoder
        from .language import probe as detector_probe
        from .retrieve import _bm25_for_system, load_lang_map

        started = time.perf_counter()
        index_ready = self.status().index_ready

        def stage(name: str, fn: Callable[[], object]) -> bool:
            try:
                fn()
                return True
            except Exception as e:
                log.warning("warmup: %s failed (%s)", name, type(e).__name__)
                return False

        encoder = stage("encoder", load_encoder)
        language = stage("language", detector_probe)
        bm25 = index_ready and stage("bm25", lambda: _bm25_for_system(domain_filter(ONLY_DOMAIN)))
        pairs: dict[tuple[str, str], bool] = {}
        if index_ready:
            try:
                pairs = ensure_translation_packs(load_lang_map())
            except Exception as e:
                log.warning("warmup: translation failed (%s)", type(e).__name__)
        return WarmupReport(
            index_ready=index_ready,
            encoder=encoder,
            bm25=bm25,
            translation={f"{a}->{b}": ok for (a, b), ok in pairs.items()},
            seconds=round(time.perf_counter() - started, 3),
            language=language,
        )

    def _options(
        self,
        req: SearchRequest,
        system: DomainRef,
        credentials: Credentials,
        context: ExecutionContext,
        search_query: str | None = None,
    ) -> QueryOptions:
        p = self._ports
        return QueryOptions(
            k=req.k,
            gate_k=req.gate_k,
            max_k=context.budget.max_k,
            system=system,
            sourcebooks=req.sources,
            notebook=req.notebook,
            use_vec=req.vector_only,
            use_per_book=req.per_source,
            use_gate=req.use_gate,
            use_intent=req.use_intent,
            content_only=req.content_only,
            credentials=credentials,
            detect_fn=p.detect_fn,
            gate_fn=p.gate_fn,
            kept_fn=p.kept_fn,
            fanout_fn=p.fanout_fn,
            translator=p.translator,
            lang_map=p.lang_map,
            query_lang_detect_fn=p.query_lang_detect_fn,
            decision_sink=p.decision_sink,
            answer_lang=getattr(req, "answer_lang", None),
            history=_turns(req),
            search_query=search_query,
            ruleset=req.ruleset,
            compare_editions=req.compare_editions,
            evidence_filters=self._filters(context, req.evidence_filter),
            workspace=context.workspace,
            passage_gate=p.passage_gate,
            gate_policy=p.gate_policy,
            rerank_provider=p.rerank_provider,
            rerank_policy=p.rerank_policy,
            rerank_guard=lambda hits: self._check_access(context, "read", hits=hits),
        )

    @staticmethod
    def _resolve_domain(req: SearchRequest) -> str | None:
        """Validated domain id (None = all); errors before any work."""
        return _domain_id(req.ruleset.system if req.ruleset is not None else req.domain)

    def _retrieve(
        self,
        req: SearchRequest,
        credentials: Credentials,
        context: ExecutionContext,
        trace: diagnostics.Trace,
        token: CancelToken | None = None,
        provider: LLMProvider | None = None,
    ) -> tuple[QueryOptions, Retrieval, str | None]:
        """`provider` (ask only) rewrites a follow-up for retrieval."""
        resolved = self._resolve_domain(req)
        failure: BasiliskError | None = None
        try:
            with (
                diagnostics.tracing(trace),
                cancel.scope(token),
                workspace_scope(context.workspace),
            ):
                self._check_access(context, "read", sources=req.sources or ())
                search_query = None
                if provider is not None and _turns(req):
                    search_query = search_text(
                        req.query, _turns(req), provider, self._ports.rewrite_fn
                    )
                opts = self._options(req, resolved, credentials, context, search_query)
                res = retrieve(req.query, opts)
                self._check_access(context, "read", hits=res.hits)
        except BasiliskError:
            raise
        except OperationCancelled as e:
            raise _stopped(e) from None
        except SourceRevokedError:
            raise AccessRevokedError("source access state is unavailable") from None
        except IndexFormatError as e:
            # No index, an older format or another encoder (store.py).
            raise IndexNotReadyError(str(e)) from None
        except RuntimeError as e:
            failure = (
                IndexNotReadyError(_redact(str(e), credentials))
                if "manifest" in str(e)
                else _failure(RetrievalError, e, credentials)
            )
        except Exception as e:
            failure = _failure(RetrievalError, e, credentials)
        if failure is not None:
            raise failure
        return opts, res, resolved

    def _decomposition_snapshot(self, req: SearchRequest, context: ExecutionContext) -> str:
        policies = self._filters(context, req.evidence_filter)
        try:
            with workspace_scope(context.workspace), evidence_scope(policies):
                build = open_index().version
                revision = lifecycle.read_state()["revision"]
        except IndexFormatError as exc:
            raise IndexNotReadyError(str(exc)) from None
        except SourceRevokedError:
            raise AccessRevokedError("source access state is unavailable") from None
        value = [build, revision, [p.fingerprint() for p in policies]]
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()

    def _decomposition_binding(self, req: SearchRequest, context: ExecutionContext) -> str:
        from dataclasses import asdict

        port = self._ports.passage_gate
        capability_key: dict[str, Any] = {"status": "off"}
        if req.use_gate:
            try:
                capabilities = (
                    port.capabilities if port is not None else GateCapabilities("jev", True)
                )
                capability_key = (
                    asdict(capabilities)
                    if isinstance(capabilities, GateCapabilities)
                    else {"status": "unavailable"}
                )
            except OperationCancelled as exc:
                raise _stopped(exc) from None
            except Exception:
                # Fingerprinting must not make an optional judge mandatory.
                # A capability transition still invalidates the older handle.
                capability_key = {"status": "unavailable"}
        domains = sorted(
            (a.id, a.version, a.grounding.value, prompt_version(a)) for a in list_adapters()
        )
        value = [
            self._decomposition_owner,
            req.model_dump(mode="json"),
            context.fingerprint(),
            context.budget.model_dump(),
            asdict(self._ports.decomposition_policy),
            asdict(self._ports.gate_policy),
            capability_key,
            domains,
            asdict(self._ports.rerank_policy),
            id(self._ports.rerank_provider),
        ]
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def prepare_decomposition(
        self, req: SearchRequest, *, context: ExecutionContext, cancel: CancelToken | None = None
    ) -> DecompositionState:
        """Compile once; keep this in-process handle to replay without new budget."""
        req = _scoped(req, _context(context))
        self._resolve_domain(req)
        policy = self._ports.decomposition_policy
        duration = min(policy.timeout_s, context.budget.deadline_s or policy.timeout_s)
        deadline = time.monotonic() + duration
        token = _token(cancel, context)
        try:
            with cancel_scope(token):
                self._check_access(context, "read", sources=req.sources or ())
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DeadlineExceededError("decomposition deadline exceeded during planning")
                plan = compile_plan(req.query, self._ports.query_planner, policy, remaining)
                limit = min(policy.max_total_candidates, context.budget.max_k)
                if len(plan.queries) > limit:
                    raise DecompositionError("query plan exceeds the shared candidate budget")
                snapshot = self._decomposition_snapshot(req, context)
                return DecompositionState(
                    binding=self._decomposition_binding(req, context),
                    snapshot=snapshot,
                    plan=plan,
                    shares=tuple(split_width(limit, len(plan.queries))),
                    deadline=deadline,
                    planner_tokens_reserved=(
                        policy.max_planner_tokens if self._ports.query_planner is not None else 0
                    ),
                )
        except BasiliskError:
            raise
        except OperationCancelled as exc:
            raise _stopped(exc) from None
        except Exception as exc:
            log.warning("query planning failed (%s)", type(exc).__name__)
            raise DecompositionError("query planning failed or exceeded its budget") from None

    def search_decomposed(
        self,
        req: SearchRequest,
        credentials: Credentials | None = None,
        *,
        context: ExecutionContext,
        state: DecompositionState | None = None,
        cancel: CancelToken | None = None,
    ) -> DecomposedSearchResult:
        """Execute each finite plan slot once, retaining separate evidence sets.

        Completed/failed slots are terminal. Same-state retries reuse outcomes,
        not planner calls, step attempts or reserved budget. Changed scope/index/
        policy rejects stale state; durable job transactions belong to callers.
        """
        req = _scoped(req, _context(context))
        token = _token(cancel, context)
        if state is None:
            state = self.prepare_decomposition(req, context=context, cancel=token)
        binding = self._decomposition_binding(req, context)
        if not isinstance(state, DecompositionState) or state.binding != binding:
            raise ScopeError("decomposition state belongs to another request or scope")
        if not state.lock.acquire(blocking=False):
            raise DecompositionBusyError("decomposition is already running")
        reused = set(state.attempted)
        try:
            with cancel_scope(token):
                self._check_access(context, "read", sources=req.sources or ())
                if state.snapshot != self._decomposition_snapshot(req, context):
                    raise DecompositionStaleError("decomposition source/index/policy changed")
                for raw in state.raw_hits.values():
                    self._check_access(context, "read", hits=raw)
                for i, query in enumerate(state.plan.queries):
                    check_cancel("decompose")
                    if i in state.attempted:
                        continue
                    remaining = state.remaining()
                    if remaining <= 0:
                        raise DeadlineExceededError("decomposition deadline exceeded")
                    share = state.shares[i]
                    state.attempted.add(i)  # reservation survives failure/cancellation
                    state.errors[i] = "INTERRUPTED"
                    subquery = req.model_copy(
                        update={
                            "query": query,
                            "k": min(req.k or share, share),
                            "gate_k": min(req.gate_k or share, share),
                        }
                    )
                    subcontext = context.model_copy(
                        update={
                            "budget": context.budget.model_copy(
                                update={"max_k": share, "deadline_s": remaining}
                            )
                        }
                    )
                    trace = diagnostics.Trace()
                    try:
                        _, result, domain = self._retrieve(
                            subquery,
                            credentials or Credentials(),
                            subcontext,
                            trace,
                            CancelToken(remaining, parent=token),
                        )
                        if state.binding != self._decomposition_binding(
                            req, context
                        ) or state.snapshot != self._decomposition_snapshot(req, context):
                            raise DecompositionStaleError("sources changed during search")
                        state.raw_hits[i] = result.hits
                        fields = self._result_fields(subquery, result, domain)
                        state.results[i] = SearchResult(
                            **fields, diagnostics=self._diagnostics(trace, context.trace.request_id)
                        )
                        del state.errors[i]
                    except (
                        AccessRevokedError,
                        ScopeError,
                        EvidencePolicyError,
                        DecompositionStaleError,
                        CancelledError,
                        DeadlineExceededError,
                    ):
                        raise
                    except BasiliskError as exc:
                        state.errors[i] = exc.code  # no source/provider exception text
                for raw in state.raw_hits.values():
                    self._check_access(context, "read", hits=raw)
                if state.binding != self._decomposition_binding(
                    req, context
                ) or state.snapshot != self._decomposition_snapshot(req, context):
                    raise DecompositionStaleError("decomposition sources changed before disclosure")
                steps = [
                    SubqueryEvidence(
                        query=q,
                        result=state.results[i].model_copy(deep=True)
                        if i in state.results
                        else None,
                        error_code=state.errors.get(i),
                        reused=i in reused,
                    )
                    for i, q in enumerate(state.plan.queries)
                ]
                status: Literal["complete", "partial", "failed"] = (
                    "complete" if not state.errors else "partial" if state.results else "failed"
                )
                output = DecomposedSearchResult(
                    query=req.query,
                    run_id=state.run_id,
                    steps=steps,
                    status=status,
                    candidates_reserved=state.candidates_reserved,
                    candidate_limit=sum(state.shares),
                    planner_tokens_reserved=state.planner_tokens_reserved,
                    planner_tokens_used=state.plan.tokens_used,
                )
                check_cancel("decompose")
                if state.remaining() <= 0:
                    raise DeadlineExceededError("decomposition deadline exceeded before disclosure")
                return output
        except OperationCancelled as exc:
            raise _stopped(exc) from None
        finally:
            state.lock.release()

    def compare_rulesets(
        self,
        req: RulesetComparisonRequest,
        credentials: Credentials | None = None,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
    ) -> RulesetComparisonResult:
        """Two explicit, separately filtered evidence sets; no inferred rule mapping."""
        req = RulesetComparisonRequest.model_validate(req.model_dump())
        req = _scoped(req, _context(context))
        _domain_id(req.left.ruleset.system)  # validate the explicit adapter before any work
        policy = self._ports.decomposition_policy
        limit = min(policy.max_total_candidates, context.budget.max_k)
        if limit < 2:
            raise ScopeError("comparison needs candidate budget for both targets")
        shares = split_width(limit, 2)
        duration = min(policy.timeout_s, context.budget.deadline_s or policy.timeout_s)
        token = CancelToken(duration, parent=_token(cancel, context))
        results: list[RulesetEvidence] = []
        raw_results: list[list[dict[str, Any]]] = []
        try:
            with cancel_scope(token):
                self._check_access(context, "read", sources=req.sources or ())
                binding = self._decomposition_binding(req, context)
                snapshot = self._decomposition_snapshot(req, context)
                for target, share in zip((req.left, req.right), shares, strict=True):
                    token.check("compare_rulesets")
                    remaining = token.remaining()
                    data = req.model_dump(exclude={"left", "right"})
                    data.update(
                        domain=target.ruleset.system,
                        ruleset=target.ruleset,
                        compare_editions=False,
                        evidence_filter=target.narrow(req.evidence_filter),
                        k=min(req.k or share, share),
                        gate_k=min(req.gate_k or share, share),
                    )
                    child = SearchRequest.model_validate(data)
                    child_context = context.model_copy(
                        update={
                            "budget": context.budget.model_copy(
                                update={"max_k": share, "deadline_s": remaining}
                            )
                        }
                    )
                    trace = diagnostics.Trace()
                    _, result, domain = self._retrieve(
                        child, credentials or Credentials(), child_context, trace, token
                    )
                    if binding != self._decomposition_binding(
                        req, context
                    ) or snapshot != self._decomposition_snapshot(req, context):
                        raise AccessRevokedError("comparison sources or execution policy changed")
                    raw_results.append(result.hits)
                    passages = []
                    for hit in result.hits:
                        meta = hit.get("metadata") or {}
                        passages.append(
                            ComparedPassage(
                                chunk_id=str(hit["id"]),
                                source_id=str(meta["sourcebook"]),
                                source_version=meta.get("source_version") or meta.get("doc_sha256"),
                                ruleset=RulesetRef(
                                    system=meta["system"],
                                    edition=meta["edition"],
                                    content_revision=meta.get("content_revision"),
                                    rules_pack_version=meta.get("rules_pack_version"),
                                ),
                            )
                        )
                    results.append(
                        RulesetEvidence(
                            target=target,
                            passages=passages,
                            status="found" if passages else "not_found",
                            source_versions_complete=bool(passages)
                            and all(p.source_version is not None for p in passages),
                            result=SearchResult(
                                **self._result_fields(child, result, domain),
                                diagnostics=self._diagnostics(trace, context.trace.request_id),
                            ),
                        )
                    )
                for raw in raw_results:
                    self._check_access(context, "read", hits=raw)
                if binding != self._decomposition_binding(
                    req, context
                ) or snapshot != self._decomposition_snapshot(req, context):
                    raise AccessRevokedError("comparison sources changed before disclosure")
                output = RulesetComparisonResult(
                    query=req.query,
                    left=results[0],
                    right=results[1],
                    candidates_reserved=sum(shares),
                )
                token.check("compare_rulesets")
                return output
        except BasiliskError:
            raise
        except OperationCancelled as exc:
            raise _stopped(exc) from None
        except Exception as exc:
            log.warning("ruleset comparison failed (%s)", type(exc).__name__)
            raise RetrievalError("ruleset comparison failed") from None

    @staticmethod
    def _result_fields(req: SearchRequest, res: Retrieval, domain: str | None) -> dict[str, Any]:
        gated = res.gated
        return dict(
            query=req.query,
            domain=domain,
            hits=[_hit(h) for h in res.hits],
            intent=res.intent,
            intent_confidence=res.intent_confidence,
            list_all=res.list_all,
            k=res.k,
            width=res.width,
            query_lang=res.query_lang,
            gate_total=None if gated is None else len(gated),
            gate_kept=None
            if gated is None
            else sum(1 for r in gated if r.get("route") == "include"),
            gate_status=res.gate_status,
        )

    @staticmethod
    def _diagnostics(trace: diagnostics.Trace, request_id: str | None, **extra: Any) -> Diagnostics:
        return Diagnostics(
            request_id=request_id,
            degraded=list(trace.degraded),
            timings_ms=dict(trace.timings_ms),
            retrieval_queries=dict(trace.retrieval_queries),
            standalone_query=trace.standalone_query,
            **extra,
        )

    # ------------------------------------------------- studio (A8.1)
    def brief(
        self,
        req: BriefRequest,
        credentials: Credentials,
        provider: LLMProvider | None = None,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
    ) -> BriefResult:
        """A briefing of the notebook's sources: passages spread across
        every document, answered on the grounded path (same rules, budget
        and citation checks as ask). No passage -> a fixed refusal, no
        provider call. answer_lang None -> the sources' main language."""
        from .studio import BRIEFING_TASK, briefing_passages

        req = _scoped(req, _context(context))
        request_id = context.trace.request_id
        cancel = _token(cancel, context)
        domain = _domain_id(req.domain)
        if domain is None:
            raise UnknownDomainError("a briefing needs one domain, not 'all'")
        self._check_access(context, "read", sources=req.sources or ())
        if provider is None:
            if getattr(credentials, req.provider) is None:
                raise MissingCredentialsError(f"no API key for provider {req.provider!r}")
            provider = make_provider(req.provider, credentials)
        t0 = time.monotonic()
        trace = diagnostics.Trace()
        failure: BasiliskError | None = None
        try:
            with (
                diagnostics.tracing(trace),
                cancel_scope(cancel),
                workspace_scope(context.workspace),
                evidence_scope(self._filters(context)),
                trace.stage("search"),
            ):
                store = open_index()
                pool, ids = store.lexical_pool(
                    notebook=req.notebook, system=domain, sourcebooks=req.sources, content_only=True
                )
                hits = briefing_passages(pool, ids, req.max_passages)
                hits = screen_hits(
                    hits, strict=resolve_adapter(domain).grounding is GroundingPolicy.STRICT
                )
                self._check_access(context, "read", hits=hits)
        except OperationCancelled as e:
            raise _stopped(e) from None
        except BasiliskError:
            raise
        except IndexFormatError as e:
            raise IndexNotReadyError(str(e)) from None
        except Exception as e:
            failure = _failure(RetrievalError, e, credentials)
        if failure is not None:
            raise failure
        langs = [h["metadata"].get("lang") for h in hits]
        lang = req.answer_lang or max(set(langs) - {None, "unknown"}, key=langs.count, default="en")
        model = str(getattr(provider, "model", type(provider).__name__))
        common = {
            "notebook": req.notebook,
            "domain": domain,
            "sources": list(dict.fromkeys(str(h["metadata"].get("sourcebook")) for h in hits)),
            "provider": req.provider,
            "model": model,
        }
        if not hits:
            return BriefResult(
                **common,
                text=refusal(lang),
                passages=0,
                latency_ms=int((time.monotonic() - t0) * 1000),
                abstained=True,
                diagnostics=self._diagnostics(trace, request_id),
            )
        usage: list[Usage] = []
        self._check_access(context, "read", hits=hits)
        try:
            with trace.stage("generate"):
                text = answer(
                    BRIEFING_TASK,
                    hits,
                    provider,
                    adapter=resolve_adapter(domain),
                    answer_lang=lang,
                    on_usage=usage.append,
                )
        except Exception as e:
            failure = _failure(ProviderError, e, credentials)
        if failure is not None:
            raise failure
        self._check_access(context, "read", hits=hits)
        used = pack_context(hits, context_budget(provider)).used
        checks = _answer_checks(text, used)
        checks.pop("not_found")
        return BriefResult(
            **common,
            text=text,
            passages=len(used),
            latency_ms=int((time.monotonic() - t0) * 1000),
            **checks,
            diagnostics=self._diagnostics(trace, request_id, usage=_token_usage(usage)),
        )

    def source_summary(
        self,
        req: SourceSummaryRequest,
        credentials: Credentials | None = None,
        provider: LLMProvider | None = None,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
    ) -> SourceSummaryResult:
        """Generated guide to one current source; never an ask/search evidence input."""
        from .source_guides import GUIDE_TASK, GUIDE_VERSION, GuideProvider, GuideUnavailable
        from .studio import briefing_passages

        context = _context(context)
        if context.corpus.sources is not None and req.source_id not in context.corpus.sources:
            raise ScopeError("summary source is outside the authorized corpus")
        if req.max_passages > context.budget.max_k:
            if "max_passages" in req.model_fields_set:
                raise ScopeError("summary passages exceed the execution budget")
            req = req.model_copy(update={"max_passages": context.budget.max_k})
        token = CancelToken(15.0, parent=_token(cancel, context))

        def snapshot() -> tuple[SourceLease, list[dict[str, Any]], str]:
            lease = self.prepare_derivative(req.source_id, context=context)
            with (
                _ingest_errors(),
                workspace_scope(context.workspace),
                evidence_scope(self._filters(context)),
            ):
                live = open_index()
                pool, ids = live.lexical_pool(
                    notebook=context.corpus.notebook,
                    system=None,
                    sourcebooks=[req.source_id],
                    content_only=True,
                )
                hits = briefing_passages(pool, ids, req.max_passages)
                signature = hashlib.sha256(
                    json.dumps([pool, ids], sort_keys=True).encode()
                ).hexdigest()
                self._check_access(context, "read", sources=(req.source_id,), hits=hits)
                return lease, hits, signature

        with _ingest_errors(), cancel_scope(token):
            check_cancel("source_summary")
            lease, hits, signature = snapshot()
            common = {
                "source_id": req.source_id,
                "source_version": lease.source_version,
                "prompt_version": GUIDE_VERSION,
            }

            def validate() -> None:
                # Navigation is a read, not an export permission grant.
                self._check_lease(lease, context, purpose="derive")
                current = self.prepare_derivative(req.source_id, context=context)
                if (
                    current.source_version != lease.source_version
                    or current.revision != lease.revision
                ):
                    raise AccessRevokedError("source summary version changed")

            def unavailable(reason: str) -> SourceSummaryResult:
                check_cancel("source_summary")
                validate()
                if snapshot()[2] != signature:
                    raise AccessRevokedError("source summary inputs changed")
                return SourceSummaryResult(**common, status="unavailable", reason=reason)

            if sum(len(hit["text"].strip()) for hit in hits) < 200:
                return unavailable("insufficient_text")
            adapters = {hit["metadata"].get("system") for hit in hits}
            if len(adapters) != 1:
                return unavailable("source_domain_unavailable")
            adapter = resolve_adapter(adapters.pop())
            hits = screen_hits(hits, strict=adapter.grounding is GroundingPolicy.STRICT)
            if not hits:
                return unavailable("insufficient_text")
            credentials = credentials or Credentials()
            if provider is None:
                if getattr(credentials, req.provider) is None:
                    return unavailable("provider_unavailable")
                provider = make_provider(req.provider, credentials)
            remaining = token.remaining()
            bounded = GuideProvider(provider, remaining if remaining is not None else 15.0)
            used = pack_context(hits, context_budget(bounded)).used
            if sum(len(hit["text"].strip()) for hit in used) < 200:
                return unavailable("insufficient_text")
            model = str(getattr(provider, "model", type(provider).__name__))
            key = hashlib.sha256(
                json.dumps(
                    [
                        common,
                        context.fingerprint(),
                        signature,
                        req.model_dump(),
                        model,
                        type(provider).__module__,
                        type(provider).__qualname__,
                        prompt_version(adapter),
                    ],
                    sort_keys=True,
                ).encode()
            ).hexdigest()

            def generate() -> SourceSummaryResult:
                check_cancel("source_summary")
                validate()
                try:
                    text = answer(
                        GUIDE_TASK,
                        used,
                        bounded,
                        adapter=adapter,
                        answer_lang=req.answer_lang or "en",
                    )
                except OperationCancelled:
                    raise
                except Exception:
                    raise GuideUnavailable("provider_failed") from None
                check_cancel("source_summary")
                checks = _answer_checks(text, used)
                if (
                    checks["not_found"]
                    or checks["invalid_citations"]
                    or not checks["citations"]
                    or len(text) > 4000
                ):
                    raise GuideUnavailable("unverified_output")
                validate()
                if snapshot()[2] != signature:
                    raise AccessRevokedError("source summary inputs changed")
                topics = list(
                    dict.fromkeys(
                        str(topic)
                        for hit in used
                        for topic in (hit["metadata"].get("section_path") or [])
                        if isinstance(topic, str) and 0 < len(topic.strip()) <= 128
                    )
                )[:8]
                return SourceSummaryResult(
                    **common,
                    status="available",
                    text=text,
                    topics=topics,
                    references=checks["citations"],
                    model=model,
                )

            try:
                result = self._source_guides.get_or_create(key, generate)
            except GuideUnavailable as exc:
                return unavailable(str(exc))
            validate()
            if snapshot()[2] != signature:
                raise AccessRevokedError("source summary inputs changed")
            check_cancel("source_summary")
            return result.model_copy(deep=True)

    # ------------------------------------------------ documents (A10.1)
    def ingest(
        self,
        req: IngestRequest,
        content: bytes,
        *,
        context: ExecutionContext,
        progress: Callable[[IngestStage], None] | None = None,
        cancel: CancelToken | None = None,
        lease: SourceLease | None = None,
    ) -> DocumentInfo:
        """Parse and index one upload into its notebook. Blocking (CPU:
        parsing, then encoding) — run it in a worker, not on a request.

        Idempotent: the same bytes in the same notebook return the
        existing document (created=False) without parsing. `progress`
        gets each stage as it starts; `cancel` stops between pages and
        before indexing. The index switches only when complete, so any
        error leaves it unchanged. Raises UnknownDomainError,
        UnsupportedDocumentError, ScannedDocumentError, EmptyDocumentError,
        IndexNotReadyError, CancelledError/DeadlineExceededError,
        IngestError.
        """
        from . import index
        from .ingest import ingest_document

        if req.notebook != _notebook_of(context):
            raise ScopeError(
                f"upload into {req.notebook!r} outside the "
                f"authorized notebook {_notebook_of(context)!r}"
            )
        cancel = _token(cancel, context)
        domain = _domain_id(
            req.ruleset.system if req.domain is None and req.ruleset is not None else req.domain
        )
        if domain is None:
            raise UnknownDomainError("an upload needs one domain, not 'all'")
        if req.ruleset is not None and req.ruleset.system != domain:
            raise UnknownDomainError("ruleset system must match the upload domain")
        sha = hashlib.sha256(content).hexdigest()
        doc_id = _doc_id(req.notebook, sha, _private_workspace(context))
        if context.corpus.sources is not None and doc_id not in context.corpus.sources:
            raise ScopeError("upload source is outside the authorized source grant")
        if lease is None:
            if context.trace.job_id is not None:
                raise AccessRevokedError("queued ingestion requires its pre-queue lease")
            lease = self.prepare_ingest(req, content, context=context)
        if lease.source_id != doc_id or lease.source_version != sha:
            raise AccessRevokedError("work lease does not match the upload")
        active_lease = lease
        metadata = self._source_metadata(doc_id, context)

        def check_write() -> None:
            self._check_lease(active_lease, context, purpose="ingest")
            self._check_access(context, "ingest", sources=(doc_id,))

        check_write()
        with _ingest_errors():
            for known in index.list_documents(req.notebook, workspace=_private_workspace(context)):
                # The same bytes made by today's parser and chunker: no
                # work. Other versions re-index it in place (P02.M01.S02.T03).
                if known.workspace != _private_workspace(context) or known.sha256 != sha:
                    continue
                stored_metadata = SourceMetadata(
                    **{
                        key: getattr(known, key, None)
                        for key in ("visibility", "valid_from", "valid_until")
                    }
                )
                if metadata is not None and metadata != stored_metadata:
                    raise AccessRevokedError("revoke the source before changing evidence metadata")
                metadata = metadata or stored_metadata
                if (
                    known.domain == domain
                    and known.format == req.format
                    and _current_manifest(known, req.ruleset, req.format, metadata)
                ):
                    check_write()
                    return _document_info(known)
        metadata = metadata or SourceMetadata()
        report = progress or (lambda stage: None)
        report("parsing")
        ocr_engine: OcrEngine | None = None
        try:
            with _ingest_errors(), cancel_scope(cancel):
                settings = get_settings()
                ocr_engine = build_default_ocr_engine(settings)
                parsed = ingest_document(
                    content,
                    domain=domain,
                    doc_id=doc_id,
                    title=req.title,
                    allow_scanned=req.allow_scanned,
                    ruleset=req.ruleset,
                    format=req.format,
                    ocr_engine=ocr_engine,
                    ocr_dpi=settings.ocr_dpi,
                    ocr_max_pixels=settings.ocr_max_pixels,
                    ocr_max_pages=settings.ocr_max_pages,
                    strict_ocr_budget=settings.ocr_strict_budget,
                )
        finally:
            # Owned here: the child process must die with this upload,
            # including on a timeout, cancellation or parse error.
            if ocr_engine is not None:
                ocr_engine.close()
        report("embedding")
        for chunk in parsed.chunks:
            chunk.update(metadata.index_fields())
        with _ingest_errors(), cancel_scope(cancel):
            check_cancel("index")
            doc = index.add_document(
                parsed.chunks,
                notebook=req.notebook,
                workspace=_private_workspace(context),
                expected_revision=active_lease.revision,
                before_commit=check_write,
                info={
                    "title": parsed.title,
                    "domain": domain,
                    "pages": parsed.pages,
                    "warnings": parsed.warnings,
                    "source_version": parsed.sha256,
                    "parser_version": parsed.parser_version,
                    "chunker_version": parsed.chunker_version,
                    "edition": parsed.edition,
                    "content_revision": parsed.content_revision,
                    "rules_pack_version": parsed.rules_pack_version,
                    "format": parsed.format,
                    "ocr_pages": parsed.ocr_pages,
                    "ocr_low_quality_pages": parsed.ocr_low_quality_pages,
                    **metadata.index_fields(),
                },
            )
        check_write()
        if context.corpus.sources is not None and doc.doc_id not in context.corpus.sources:
            raise AccessRevokedError("indexed source is outside the current grant")
        report("ready")
        check_write()
        return _document_info(doc)

    def delete_document(self, doc_id: str, *, context: ExecutionContext) -> None:
        """Remove one source of the context's notebook from the index (new
        build, nothing re-encoded). DocumentNotFoundError when this
        notebook has no such document — another notebook's is never
        touched."""
        from . import index

        notebook = _notebook_of(context)
        if context.corpus.sources is not None and doc_id not in context.corpus.sources:
            raise DocumentNotFoundError("document is outside the authorized source grant")
        self._check_access(context, "revoke", sources=(doc_id,))
        self._delete_shadow_artifacts(doc_id)
        with _ingest_errors():
            removed = index.remove_document(
                doc_id, notebook=notebook, workspace=_private_workspace(context)
            )
        if not removed:
            raise DocumentNotFoundError(f"no document {doc_id!r} in notebook {notebook!r}")

    def list_documents(self, *, context: ExecutionContext) -> list[DocumentInfo]:
        """Sources of the context's notebook, in the order they were
        added."""
        from . import index

        notebook = _notebook_of(context)
        self._check_access(context, "read", sources=context.corpus.sources or ())
        policies = self._filters(context)
        with _ingest_errors():
            documents = [
                d
                for d in index.list_documents(notebook, workspace=_private_workspace(context))
                if (context.corpus.sources is None or d.doc_id in context.corpus.sources)
                and all(f.matches(_document_metadata(d)) for f in policies)
            ]
            self._check_access(
                context, "read", hits=[{"metadata": _document_metadata(d)} for d in documents]
            )
            return [_document_info(d) for d in documents]

    def publish_public(
        self,
        spec: PublicCorpusSpec,
        content: bytes,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
        lease: SourceLease | None = None,
    ) -> PublicCorpusInfo:
        """Publish caller-verified rights and bytes into an immutable namespace.

        No upload flag can promote private content. A separate trusted
        publisher grant is required, and a namespace cannot change its bytes,
        rights or parser configuration. Corrections use a new version.
        """
        from . import index
        from .ingest import ingest_document

        context = _context(context)
        if context.corpus.kind != "library" or (
            context.corpus.sources is not None and spec.source_id not in context.corpus.sources
        ):
            raise ScopeError("public publication requires its explicit library scope")
        token = _token(cancel, context)
        with _ingest_errors(), cancel_scope(token):
            check_cancel("publish_public")
            allowed = False
            authorize = self._ports.public_publication_authorizer
            if authorize is not None:
                try:
                    allowed = authorize(spec, context) is True
                except OperationCancelled:
                    raise
                except Exception as exc:
                    log.warning("public publication denied (%s)", type(exc).__name__)
            check_cancel("publish_public")
            if not allowed:
                raise ReviewDeniedError("public publication is not authorized")
            if hashlib.sha256(content).hexdigest() != spec.source_sha256:
                raise PublicCorpusConflictError("publication bytes do not match the approved hash")
            if lease is None:
                if context.trace.job_id is not None:
                    raise AccessRevokedError("queued publication requires its pre-queue lease")
                lease = self.prepare_publication(spec, context=context)
            if lease.source_id != spec.source_id or lease.source_version != spec.source_sha256:
                raise AccessRevokedError("work lease does not match the publication")
            active_lease = lease
            self._check_lease(active_lease, context, purpose="ingest")
            expected_revision = active_lease.revision

            def check_public() -> None:
                self._check_lease(active_lease, context, purpose="ingest")
                self._check_access(context, "ingest", sources=(spec.source_id,))
                try:
                    current = authorize is not None and authorize(spec, context) is True
                except OperationCancelled:
                    raise
                except Exception:
                    current = False
                if not current:
                    raise ReviewDeniedError("public publication is no longer authorized")

            check_public()
            metadata = self._source_metadata(spec.source_id, context)
            if metadata is None:
                manifest, _ = index._read_manifest_only(get_settings())
                stored = (manifest or {}).get("documents", {}).get(spec.source_id, {})
                metadata = SourceMetadata(
                    **{key: stored.get(key) for key in ("visibility", "valid_from", "valid_until")}
                )
            parsed = ingest_document(
                content,
                domain=spec.ruleset.system,
                doc_id=spec.source_id,
                ruleset=spec.ruleset,
                format=spec.format,
            )
            for chunk in parsed.chunks:
                chunk.update(metadata.index_fields())
            check_cancel("publish_public")
            try:
                doc = index.add_document(
                    parsed.chunks,
                    notebook=None,
                    public_spec=spec,
                    expected_revision=expected_revision,
                    before_commit=check_public,
                    info={
                        "domain": spec.ruleset.system,
                        "pages": parsed.pages,
                        "warnings": parsed.warnings,
                        "source_version": parsed.sha256,
                        "parser_version": parsed.parser_version,
                        "chunker_version": parsed.chunker_version,
                        "edition": parsed.edition,
                        "content_revision": parsed.content_revision,
                        "rules_pack_version": parsed.rules_pack_version,
                        "format": parsed.format,
                        **metadata.index_fields(),
                    },
                )
            except ValueError:
                check_cancel("publish_public")
                raise PublicCorpusConflictError(
                    "public namespace conflicts with its publication"
                ) from None
            lifecycle.require_revision(spec.source_id, None, None, expected_revision)
            check_public()
            return PublicCorpusInfo(
                source_id=doc.doc_id,
                namespace=spec.namespace,
                spec=spec,
                chunks=doc.chunks,
                created=doc.created,
            )

    def prepare_publication(
        self, spec: PublicCorpusSpec, *, context: ExecutionContext
    ) -> SourceLease:
        """Capture a public write lease before queueing; never refresh on retry."""
        context = _context(context)
        if context.corpus.kind != "library":
            raise ScopeError("public publication lease needs a library corpus")
        self._check_access(context, "ingest", sources=(spec.source_id,))
        authorize = self._ports.public_publication_authorizer
        allowed = False
        if authorize is not None:
            try:
                allowed = authorize(spec, context) is True
            except OperationCancelled as exc:
                raise _stopped(exc) from None
            except Exception as exc:
                log.warning("public publication lease denied (%s)", type(exc).__name__)
        if not allowed:
            raise ReviewDeniedError("public publication is not authorized")
        try:
            revision = lifecycle.revision(spec.source_id, None, None)
        except SourceRevokedError:
            raise AccessRevokedError("source access state is unavailable") from None
        return SourceLease(
            source_id=spec.source_id,
            source_version=spec.source_sha256,
            scope_fingerprint=context.fingerprint(),
            revision=revision,
            purpose="ingest",
        )

    def list_public_corpora(self, *, context: ExecutionContext) -> list[PublicCorpusInfo]:
        """License/edition metadata only for the caller's granted public sources."""
        from . import index

        context = _context(context)
        if context.corpus.kind != "library":
            raise ScopeError("public catalogue needs a library corpus")
        self._check_access(context, "read", sources=context.corpus.sources or ())
        with _ingest_errors():
            manifest, _ = index._read_manifest_only(get_settings())
            result = []
            evidence = []
            state = lifecycle.read_state()
            policies = self._filters(context)
            for source_id, entry in (manifest or {}).get("documents", {}).items():
                if entry.get("public_spec") is None or (
                    context.corpus.sources is not None and source_id not in context.corpus.sources
                ):
                    continue
                meta = {**entry, "sourcebook": source_id, "system": entry.get("domain")}
                if not lifecycle.visible(meta, state) or not all(f.matches(meta) for f in policies):
                    continue
                spec = PublicCorpusSpec.model_validate(entry["public_spec"])
                if source_id != spec.source_id or entry["sha256"] != spec.source_sha256:
                    raise IndexNotReadyError("public catalogue identity mismatch")
                result.append(
                    PublicCorpusInfo(
                        source_id=source_id,
                        namespace=spec.namespace,
                        spec=spec,
                        chunks=entry["chunks"],
                    )
                )
                evidence.append({"metadata": meta})
            self._check_access(context, "read", hits=evidence)
            return result

    def revoke_source(self, source_id: str, *, context: ExecutionContext) -> int:
        """Invalidate queued/in-flight work and reads, including public withdrawal.

        This requires a live trusted service grant. New synchronous ingest
        is a separate explicit write intent; queued retries keep their old
        lease and cannot silently restore the source.
        """
        from . import index
        from .retrieve import _BM25_CACHE
        from .store import clear_cache

        context = _context(context)
        self._check_access(context, "revoke", sources=(source_id,), require_authorizer=True)
        self._delete_shadow_artifacts(source_id)
        with _ingest_errors(), index._write_lock(get_settings().index_dir):
            workspace = _private_workspace(context) if context.corpus.notebook is not None else None
            _, live = index._read_live(get_settings())
            known = live is not None and any(
                r.metadata.get("sourcebook") == source_id
                and r.metadata.get("notebook") == context.corpus.notebook
                and r.metadata.get("workspace") in (None, workspace)
                for r in live.rows
            )
            if live is not None and any(
                r.metadata.get("sourcebook") == source_id
                and r.metadata.get("notebook") == context.corpus.notebook
                and r.metadata.get("workspace") is None
                for r in live.rows
            ):
                # Legacy notebooks have no tenant field: their already
                # authorized global notebook identity owns the stored key.
                workspace = None
            epoch = lifecycle.revoke_locked(
                source_id,
                context.corpus.notebook,
                workspace,
                include_legacy=context.corpus.notebook is not None and not known,
            )
        clear_cache()
        _BM25_CACHE.clear()
        return epoch

    def prepare_derivative(self, source_id: str, *, context: ExecutionContext) -> SourceLease:
        """Capture before queueing an export/derivative; preserve in its job."""
        context = _context(context)
        self._check_access(context, "read", sources=(source_id,))
        with (
            _ingest_errors(),
            workspace_scope(context.workspace),
            evidence_scope(self._filters(context)),
        ):
            store = open_index()
            rows = [
                r
                for r, keep in zip(
                    store.rows,
                    store.mask(
                        notebook=context.corpus.notebook,
                        system=None,
                        sourcebooks=[source_id],
                        content_only=False,
                    ),
                    strict=True,
                )
                if keep
            ]
            versions = {
                r.metadata.get("source_version") or r.metadata.get("doc_sha256") for r in rows
            }
            if not rows or len(versions) != 1 or None in versions:
                raise AccessRevokedError("source version is unavailable")
            lease = SourceLease(
                source_id=source_id,
                source_version=str(versions.pop()),
                scope_fingerprint=context.fingerprint(),
                purpose="derive",
                revision=int(rows[0].metadata.get("access_revision", 0)),
                storage_workspace=rows[0].metadata.get("workspace"),
            )
            self._check_lease(lease, context, purpose="derive")
            self._check_access(
                context, "read", sources=(source_id,), hits=[{"metadata": r.metadata} for r in rows]
            )
            return lease

    def validate_derivative(self, lease: SourceLease, *, context: ExecutionContext) -> None:
        """Revalidate current ACL/version/epoch before a worker publishes READY/export."""
        context = _context(context)
        self._check_lease(lease, context, purpose="derive")
        self._check_access(context, "export", sources=(lease.source_id,))
        current = self.prepare_derivative(lease.source_id, context=context)
        if current.source_version != lease.source_version or current.revision != lease.revision:
            raise AccessRevokedError("derivative source changed")

    def lookup_citation(
        self, request: CitationLookupRequest, *, context: ExecutionContext
    ) -> Citation | None:
        """Exact current version and scope, never a global raw chunk-id lookup."""
        context = _context(context)
        if context.corpus.sources is not None and request.source_id not in context.corpus.sources:
            return None
        self._check_access(context, "read", sources=(request.source_id,))
        with (
            _ingest_errors(),
            workspace_scope(context.workspace),
            evidence_scope(self._filters(context)),
        ):
            store = open_index()
            mask = store.mask(
                notebook=context.corpus.notebook,
                system=None,
                sourcebooks=[request.source_id],
                content_only=False,
            )
            for row, keep in zip(store.rows, mask, strict=True):
                if (
                    not keep
                    or row.id != request.chunk_id
                    or (row.metadata.get("source_version") or row.metadata.get("doc_sha256"))
                    != request.source_version
                ):
                    continue
                hit = {"id": row.id, "text": row.text, "metadata": row.metadata}
                adapter = resolve_adapter(row.metadata.get("system"))
                if adapter.grounding is GroundingPolicy.STRICT and not screen_hits(
                    [hit], strict=True
                ):
                    return None
                page = row.metadata.get("page")
                marker = (
                    f"[{request.source_id}, p.{page}]"
                    if page is not None
                    else f"[{request.source_id}, lines.{row.metadata.get('line_start')}-"
                    f"{row.metadata.get('line_end')}]"
                )
                found, _ = citations.resolve(marker, [hit])
                self._check_access(context, "read", sources=(request.source_id,), hits=[hit])
                return _citation(found[0]) if found else None
        return None

    def search(
        self,
        req: SearchRequest,
        credentials: Credentials | None = None,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
    ) -> SearchResult:
        """Retrieval only (no LLM), inside `context` (corpus, budget,
        trace — required, never implied). Credentials feed the optional
        Jev intent/gate; without a key those stages fall back (fail-safe).
        `context.trace.request_id` is echoed in diagnostics; `cancel` (or
        the budget's deadline) stops the request between stages
        (CancelledError / DeadlineExceededError)."""
        req = _scoped(req, _context(context))
        trace = diagnostics.Trace()
        _, res, domain = self._retrieve(
            req, credentials or Credentials(), context, trace, _token(cancel, context)
        )
        return SearchResult(
            **self._result_fields(req, res, domain),
            diagnostics=self._diagnostics(trace, context.trace.request_id),
        )

    def _provider(
        self,
        req: AskRequest,
        credentials: Credentials,
        provider: LLMProvider | None,
        attempts: list[Attempt] | None = None,
    ) -> LLMProvider:
        """Injected provider, else the allowed policy's providers (T02);
        a bad domain is reported before a missing key."""
        self._resolve_domain(req)
        if provider is not None:
            return provider
        policy = req.policy
        names = tuple(policy.providers) if policy and policy.providers else (req.provider,)
        limit = policy.max_attempts if policy else 1
        built: list[LLMProvider] = []
        for name in names[:limit]:
            if getattr(credentials, name) is None:
                raise MissingCredentialsError(f"no API key for provider {name!r}")
            built.append(make_provider(name, credentials))
        if policy is None and len(built) == 1:
            return built[0]
        return RoutedProvider(
            built,
            max_attempts=limit,
            context_tokens=policy.context_tokens if policy else None,
            completion_reserve_tokens=(policy.completion_reserve_tokens if policy else None),
            on_attempt=attempts.append if attempts is not None else None,
        )

    def ask_stream(
        self,
        req: AskRequest,
        credentials: Credentials,
        provider: LLMProvider | None = None,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
        verifier: LLMProvider | None = None,
    ) -> Iterator[StreamEvent]:
        """Streaming ask: StreamMeta, StreamToken..., StreamDone.

        Domain/key/retrieval errors raise HERE, before the iterator is
        returned, so a server can still answer with a plain HTTP error.
        Provider failures surface while iterating, as ProviderError.
        Stopping iteration early closes the provider stream. `cancel`
        (C10.3) is checked between stages and after every chunk: a
        cancelled or late request closes the provider stream and raises
        CancelledError / DeadlineExceededError — from any thread, the
        worker is free within one chunk.
        """
        req = _scoped(req, _context(context))
        request_id = context.trace.request_id
        attempts: list[Attempt] = []
        provider = self._provider(req, credentials, provider, attempts)
        t0 = time.monotonic()
        trace = diagnostics.Trace()
        token = _token(cancel, context)
        opts, res, domain = self._retrieve(req, credentials, context, trace, token, provider)
        fields = self._result_fields(req, res, domain)
        answer_info = self._answer_info(res, provider, opts)
        used = self._used(res, provider)
        mode = _effective_mode(req.mode, resolve_adapter(domain).grounding)
        explicit = req.mode is not None
        stream_tokens = not (explicit and mode is GroundingPolicy.STRICT)

        def events() -> Iterator[StreamEvent]:
            self._check_access(context, "read", hits=res.hits)
            yield StreamMeta(
                result=SearchResult(**fields, diagnostics=self._diagnostics(trace, request_id)),
                mode=mode.value,
            )
            if explicit and mode is GroundingPolicy.STANDARD:
                yield StreamStatus(phase="provisional")
            parts: list[str] = []
            usage: list[Usage] = []
            failure: BasiliskError | None = None
            try:
                with trace.stage("generate"):
                    if token is not None:
                        token.check("generate")
                    self._check_access(context, "read", hits=used)
                    chunks = generate_stream(req.query, res, provider, opts, on_usage=usage.append)
                    resolver = citations.StreamResolver(used)
                    try:
                        for chunk in chunks:
                            if token is not None:
                                token.check("generate")
                            self._check_access(context, "read", hits=used)
                            parts.append(chunk)
                            if stream_tokens:
                                yield StreamToken(text=chunk)
                                for c in resolver.feed(chunk):
                                    self._check_access(context, "read", hits=used)
                                    yield StreamCitation(citation=_citation(c))
                    finally:
                        close = getattr(chunks, "close", None)
                        if close is not None:
                            close()  # stops the provider stream
            except GeneratorExit:
                raise
            except OperationCancelled as e:
                raise _stopped(e) from None
            except BasiliskError as e:
                failure = _failure(type(e), e, credentials)
            except Exception as e:
                failure = _failure(ProviderError, e, credentials)
            if failure is not None:
                raise failure
            answer = "".join(parts)
            self._check_access(context, "read", hits=res.hits)
            if explicit:
                yield StreamStatus(phase="verifying")
            with trace.stage("verify"):
                checked = _verification(answer, used, provider, verifier, mode, explicit)
            if checked is not None and checked.status == "unavailable":
                trace.degrade("verification")
            published = _publish_mode(
                answer, used, mode, checked, opts.answer_lang or res.query_lang
            )
            final_answer = published.pop("answer")
            abstained = published.pop("abstained", self._abstained(res, opts, provider))
            if explicit and mode is GroundingPolicy.STRICT and not abstained:
                yield StreamVerified(text=final_answer)
            used_provider = _used_name(provider, req)
            model = str(getattr(provider, "model", type(provider).__name__))
            yield StreamDone(
                result=AskResult(
                    **fields,
                    answer=final_answer,
                    provider=used_provider,
                    model=model,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    abstained=abstained,
                    mode=mode.value,
                    **published,
                    diagnostics=self._diagnostics(
                        trace,
                        request_id,
                        usage=_token_usage(usage),
                        route=_route(req),
                        provider_attempts=_attempts(attempts, request_id),
                        **answer_info,
                    ),
                )
            )

        return events()

    def ask(
        self,
        req: AskRequest,
        credentials: Credentials,
        provider: LLMProvider | None = None,
        *,
        context: ExecutionContext,
        cancel: CancelToken | None = None,
        verifier: LLMProvider | None = None,
    ) -> AskResult:
        """Retrieve, then answer with `req.provider` and its key from
        `credentials` (or an injected provider, e.g. a test fake).
        `cancel` is honored up to the provider call; a generation in one
        piece cannot be interrupted — use ask_stream for that."""
        req = _scoped(req, _context(context))
        request_id = context.trace.request_id
        cancel = _token(cancel, context)
        attempts: list[Attempt] = []
        provider = self._provider(req, credentials, provider, attempts)
        t0 = time.monotonic()
        trace = diagnostics.Trace()
        opts, res, domain = self._retrieve(req, credentials, context, trace, cancel, provider)
        if cancel is not None:
            try:
                cancel.check("generate")
            except OperationCancelled as e:
                raise _stopped(e) from None
        answer_info = self._answer_info(res, provider, opts)
        cache = self._ports.answer_cache
        cache_key = None
        if cache is not None:
            cache_key = answer_cache_key(
                req,
                context,
                provider=_used_name(provider, req),
                model=str(getattr(provider, "model", type(provider).__name__)),
                prompt_version=answer_info["prompt_version"],
                answer_lang=opts.answer_lang or res.query_lang,
            )
            hit = cache.get(cache_key)
            if hit is not None:
                return _cache_hit(hit, request_id)
        usage: list[Usage] = []
        failure: BasiliskError | None = None
        self._check_access(context, "read", hits=res.hits)
        try:
            with trace.stage("generate"):
                text = generate(req.query, res, provider, opts, on_usage=usage.append)
        except Exception as e:
            failure = _failure(ProviderError, e, credentials)
        if failure is not None:
            raise failure
        self._check_access(context, "read", hits=res.hits)
        used = self._used(res, provider)
        mode = _effective_mode(req.mode, resolve_adapter(domain).grounding)
        explicit = req.mode is not None
        with trace.stage("verify"):
            checked = _verification(text, used, provider, verifier, mode, explicit)
        if checked is not None and checked.status == "unavailable":
            trace.degrade("verification")
        published = _publish_mode(text, used, mode, checked, opts.answer_lang or res.query_lang)
        final_answer = published.pop("answer")
        abstained = published.pop("abstained", self._abstained(res, opts, provider))
        result = AskResult(
            **self._result_fields(req, res, domain),
            answer=final_answer,
            provider=_used_name(provider, req),
            abstained=abstained,
            mode=mode.value,
            **published,
            model=str(getattr(provider, "model", type(provider).__name__)),
            latency_ms=int((time.monotonic() - t0) * 1000),
            diagnostics=self._diagnostics(
                trace,
                request_id,
                usage=_token_usage(usage),
                route=_route(req),
                provider_attempts=_attempts(attempts, request_id),
                cache="miss" if cache_key is not None else None,
                **answer_info,
            ),
        )
        if cache is not None and cache_key is not None:
            cache.put(cache_key, result)
        return result

    @staticmethod
    def _used(res: Retrieval, provider: LLMProvider) -> list[dict[str, Any]]:
        """The passages the answer prompt carries (pack_context)."""
        return pack_context(res.hits, context_budget(provider), conflicts=res.conflicts).used

    @staticmethod
    def _abstained(res: Retrieval, opts: QueryOptions, provider: LLMProvider | None = None) -> bool:
        evidence = (
            res.hits
            if provider is None
            else pack_context(res.hits, context_budget(provider), conflicts=res.conflicts).used
        )
        constrained = (
            opts.ruleset is not None
            or opts.evidence_filters
            or opts.gate_policy.require_verification
            or bool(res.conflicts)
        )
        return (constrained and not evidence) or abstains(
            res.hits, resolve_adapter(domain_filter(opts.system))
        )

    @staticmethod
    def _answer_info(res: Retrieval, provider: LLMProvider, opts: QueryOptions) -> dict[str, Any]:
        """Prompt version and the CONTEXT packing the prompt used (the same
        pure pack_context over the same hits and budget)."""
        pack = pack_context(res.hits, context_budget(provider), conflicts=res.conflicts)
        adapter = resolve_adapter(domain_filter(opts.system))
        return {
            "prompt_version": prompt_version(adapter, pageless=uses_line_locators(pack.used)),
            "used_hits": len(pack.used),
            "dropped_hits": len(pack.dropped),
        }


__all__ = [
    "MAX_K",
    "AccessRequest",
    "AccessRevokedError",
    "AskRequest",
    "AskResult",
    "AuthorityClaim",
    "AuthorityDecision",
    "AuthorityRequest",
    "AuthorityResult",
    "AuthorizedCorpus",
    "BasiliskError",
    "BriefRequest",
    "BriefResult",
    "CancelToken",
    "CancelledError",
    "Citation",
    "CitationLookupRequest",
    "ClaimVerdict",
    "ComparedPassage",
    "Credentials",
    "CrossEncoderReranker",
    "DeadlineExceededError",
    "DecomposedSearchResult",
    "DecompositionBusyError",
    "DecompositionError",
    "DecompositionPolicy",
    "DecompositionStaleError",
    "DecompositionState",
    "Diagnostics",
    "DocumentFormat",
    "DocumentInfo",
    "DocumentNotFoundError",
    "DocumentParseError",
    "DomainInfo",
    "EmptyDocumentError",
    "EmptyParseError",
    "EvidenceFilter",
    "EvidencePolicyError",
    "EvidenceSpan",
    "ExecutionBudget",
    "ExecutionContext",
    "GateCapabilities",
    "GatePolicy",
    "GateResult",
    "HistoryTurn",
    "Hit",
    "IndexNotReadyError",
    "IngestError",
    "IngestRequest",
    "IngestStage",
    "JevPassageGate",
    "LocalThresholdGate",
    "MissingCredentialsError",
    "NoOpPassageGate",
    "OcrBudgetError",
    "ParseLimitError",
    "ParsedBlock",
    "ParsedDocument",
    "ParserLimits",
    "PassageGate",
    "PlanRequest",
    "Ports",
    "ProviderAttempt",
    "ProviderError",
    "PublicCorpusConflictError",
    "PublicCorpusInfo",
    "PublicCorpusSpec",
    "PublicLicense",
    "QueryPlanner",
    "RagEngine",
    "RerankPolicy",
    "RerankProvider",
    "RerankRequest",
    "RerankScores",
    "RetrievalError",
    "ReviewDeniedError",
    "RulesetComparisonRequest",
    "RulesetComparisonResult",
    "RulesetEvidence",
    "RulesetRef",
    "RulesetTarget",
    "ScannedDocumentError",
    "ScopeError",
    "ScreeningReviewHit",
    "ScreeningReviewRequest",
    "ScreeningReviewResult",
    "ScreeningSignal",
    "SearchRequest",
    "SearchResult",
    "SourceLease",
    "SourceMetadata",
    "SourceSummaryRequest",
    "SourceSummaryResult",
    "SourceVersion",
    "Status",
    "StreamCitation",
    "StreamDone",
    "StreamEvent",
    "StreamMeta",
    "StreamStatus",
    "StreamToken",
    "StreamVerified",
    "SubqueryEvidence",
    "SubqueryPlan",
    "TermInfo",
    "TokenUsage",
    "TraceContext",
    "UnknownDomainError",
    "UnsupportedDocumentError",
    "VerificationResult",
    "VerificationUsage",
    "WarmupReport",
    "parse_document",
    "resolve_authority",
]
