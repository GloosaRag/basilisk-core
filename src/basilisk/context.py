"""Execution context of one core call (TZ v2 P01.M01.S01.T01).

Why: the scope of a query used to be `SearchRequest.notebook`, where None
silently meant "the shared library" — a caller that forgot the notebook
got the library instead of an error (INV-01/02). The server decides who
may read what; the core only executes inside what it is given, so every
data call takes an ExecutionContext with an explicit corpus and no
default.

Rights stay with the server: there is no principal, role or capability
here, only the result of the decision (the authorized corpus). Keys are
not here either — they travel separately as short-lived Credentials — so
a context is safe to log, to key a cache on and to put in a job payload.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_K = 50
# Opaque caller id (the server uses UUIDs); no path or filter syntax.
NOTEBOOK_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
# Workspace ids may carry a kind prefix ("user:<uuid>" until workspaces
# exist on the server, P01.M02.S01.T01).
WORKSPACE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_:-]{0,79}$"
# Accepts what the server takes from X-Request-ID ([A-Za-z0-9._-], may
# start with "." or "-"); no spaces, slashes or control characters.
TRACE_ID_PATTERN = r"^[A-Za-z0-9._:-]{1,128}$"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AuthorizedCorpus(_Model):
    """What one call may read, as decided by the caller.

    `library` = the shared public library; `notebook` = one notebook's
    sources only, never the library or another notebook. `sources` narrows
    further: None = every source of that corpus, () = nothing (an honest
    empty, not "everything").
    """

    kind: Literal["library", "notebook"]
    notebook: str | None = Field(default=None, pattern=NOTEBOOK_ID_PATTERN)
    sources: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def _notebook_matches_kind(self) -> AuthorizedCorpus:
        if (self.kind == "notebook") != (self.notebook is not None):
            raise ValueError(
                f"corpus kind {self.kind!r} with notebook {self.notebook!r}: "
                "a notebook corpus names its notebook, the library none")
        return self

    @classmethod
    def library(cls, sources: tuple[str, ...] | None = None
                ) -> AuthorizedCorpus:
        return cls(kind="library", sources=sources)

    @classmethod
    def of_notebook(cls, notebook: str,
                    sources: tuple[str, ...] | None = None
                    ) -> AuthorizedCorpus:
        return cls(kind="notebook", notebook=notebook, sources=sources)


class ExecutionBudget(_Model):
    """Limits the caller grants this call. `deadline_s` starts when the
    core receives the call; past it the call stops between stages
    (DeadlineExceededError)."""

    max_k: int = Field(default=MAX_K, ge=1, le=MAX_K)
    deadline_s: float | None = Field(default=None, gt=0)


class TraceContext(_Model):
    """Correlation ids echoed in diagnostics and logs (never secrets)."""

    request_id: str | None = Field(default=None, pattern=TRACE_ID_PATTERN)
    job_id: str | None = Field(default=None, pattern=TRACE_ID_PATTERN)


class ExecutionContext(_Model):
    """Everything a core call needs to know about its caller except keys.

    `workspace` is the tenant the call runs for: it keys caches and logs,
    it grants nothing — the corpus is the grant.
    """

    workspace: str = Field(pattern=WORKSPACE_ID_PATTERN)
    corpus: AuthorizedCorpus
    budget: ExecutionBudget = ExecutionBudget()
    trace: TraceContext = TraceContext()

    @classmethod
    def local(cls, corpus: AuthorizedCorpus | None = None
              ) -> ExecutionContext:
        """The CLI and evals: one local operator over the shared library
        (or the corpus given)."""
        return cls(workspace="local",
                   corpus=corpus or AuthorizedCorpus.library())

    def fingerprint(self) -> str:
        """Stable id of the scope (workspace + corpus; source order does not
        matter): two callers may share a cached item only if they share
        this value. Budget and trace are left out — they do not change what
        may be read — so a cache of RESULTS must add the request and
        `budget.max_k` (it caps the default k) to its key. Pure."""
        corpus = self.corpus.model_dump()
        if corpus["sources"] is not None:
            corpus["sources"] = sorted(corpus["sources"])
        scope = json.dumps({"workspace": self.workspace, "corpus": corpus},
                           sort_keys=True)
        return hashlib.sha256(scope.encode()).hexdigest()[:32]
