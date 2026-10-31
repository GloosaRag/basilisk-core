"""Index storage: versioned snapshots served by exact search (TZ C5.2-C5.4).

Why: retrieval already ranked by exact numpy cosine over vectors fetched
from Chroma page by page on every query (HNSW was entry-sensitive,
ARCHITECTURE §4), and BM25 re-read the book JSONLs. Chroma was a slow
store with server-side CVEs we never used. A snapshot is the vectors and
the chunk rows of one build, loaded once per process:

  <index>/builds/<build_id>/vectors.npy   float32 N x dim, unit rows
  <index>/builds/<build_id>/chunks.jsonl  {"id", "text", "metadata"} per row
  <index>/meta.json                       manifest (format 2), names the build

A build is written beside the live one and checked, then meta.json is
swapped atomically (temp file + os.replace): a crash mid-build leaves the
previous index serving. Filters are boolean masks; texts are only copied
for the top-k.

Notebook isolation (TZ A4.3): every row belongs to one notebook (metadata
`notebook`) or, without it, to the shared library. Every read method takes
`notebook` as a keyword with no default, so a store query cannot forget
the scope; None selects the library, never "every notebook".
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

import numpy as np
import numpy.typing as npt

from .evidence import EvidenceFilter
from .rulesets import RulesetRef

MANIFEST_FORMAT = 2
VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.jsonl"


class IndexFormatError(RuntimeError):
    """The index on disk cannot serve: missing, older format, other model."""


@dataclass(frozen=True)
class Row:
    id: str
    text: str
    metadata: dict[str, Any]


ScoreKind = Literal["cosine", "rrf"]


class Hit(TypedDict):
    """One retrieved chunk, the same shape in every retrieval mode (C6.5).

    Why (audit CORE-37): hybrid hits rebuilt four metadata fields by hand,
    so `lang` and the schema-2 fields (chunk_id, page_label, offsets, bbox)
    vanished whenever BM25 had signal. Metadata is now always the store
    row's. `id` is the chunk id. `score` compares only within one
    `score_kind` of one ranking; `rank_sources` is the hit's 1-based rank
    in each ranking that voted for it ("vector", "bm25").
    """

    id: str
    text: str
    metadata: dict[str, Any]
    score: float
    score_kind: ScoreKind
    rank_sources: dict[str, int]
    page: int | None


def make_hit(row: Row, score: float, score_kind: ScoreKind,
             rank_sources: dict[str, int]) -> Hit:
    """Pure. Copies metadata so a consumer can never edit the store."""
    return Hit(id=row.id, text=row.text, metadata=deepcopy(row.metadata),
               score=float(score), score_kind=score_kind,
               rank_sources=dict(rank_sources),
               page=row.metadata.get("page"))


class VectorStore(Protocol):
    """What retrieval needs from storage (C5.3)."""

    @property
    def version(self) -> str: ...

    def search(self, vector: npt.NDArray[np.float32], *, notebook: str | None,
               system: str | None, sourcebooks: Sequence[str] | None,
               content_only: bool, k: int) -> list[Hit]: ...

    def count(self, *, notebook: str | None, system: str | None,
              sourcebooks: Sequence[str] | None, content_only: bool) -> int: ...

    def lexical_pool(self, *, notebook: str | None, system: str | None,
                     sourcebooks: Sequence[str] | None,
                     content_only: bool) -> tuple[list[dict[str, Any]], list[str]]: ...

    def sourcebooks(self, system: str | None, *,
                    notebook: str | None) -> list[str]: ...


class ExactStore:
    """One loaded build. Read-only and thread-safe after construction."""

    def __init__(self, build_id: str, vectors: npt.NDArray[np.float32],
                 rows: Sequence[Row]) -> None:
        if vectors.ndim != 2 or vectors.shape[0] != len(rows):
            raise IndexFormatError(
                f"build {build_id}: {vectors.shape[0]} vectors for "
                f"{len(rows)} rows")
        self._version = build_id
        self._selection_key: tuple[object, ...] = ()
        self._encoder_identity: tuple[str, str | None] | None = None
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.rows = list(rows)
        meta = [r.metadata for r in self.rows]
        self._notebook = np.array([m.get("notebook") for m in meta], dtype=object)
        self._system = np.array([m.get("system") for m in meta], dtype=object)
        self._book = np.array([m.get("sourcebook") for m in meta], dtype=object)
        self._content = np.array(
            [m.get("page_type", "Content") == "Content" for m in meta], dtype=bool)

    @property
    def version(self) -> str:
        return self._version

    @property
    def encoder_identity(self) -> tuple[str, str | None] | None:
        """Manifest-bound model/revision; unlabelled injected stores stay legacy."""
        return self._encoder_identity

    @property
    def selection_key(self) -> tuple[object, ...]:
        """Additional corpus identity for scoped BM25 caches."""
        return self._selection_key

    def select_workspace(self, workspace: str) -> ExactStore:
        """Pure. Narrow before ranking and before constructing lexical caches.

        Legacy notebook rows have globally authorized notebook identities;
        new tenant rows also require the exact workspace. Unlicensed legacy
        library rows remain local-operator data, never automatically public.
        """
        positions = [i for i, row in enumerate(self.rows)
            if (row.metadata.get("workspace") in (None, workspace)
                if row.metadata.get("notebook") is not None else
                workspace == "local" or row.metadata.get("public_namespace") is not None)]
        view = ExactStore(self.version, self.vectors[positions],
                          [self.rows[i] for i in positions])
        view._encoder_identity = self._encoder_identity
        view._selection_key = (*self.selection_key, ("workspace", workspace))
        return view

    def select_ruleset(self, ruleset: RulesetRef, *, compare_editions: bool = False
                       ) -> ExactStore:
        """A read-only view of one build, filtered before any ranking.

        Vector, lexical and source-language planning all see these same
        rows. The original build is never modified or re-indexed.
        """
        ruleset.require_edition()
        positions = [i for i, row in enumerate(self.rows)
                     if ruleset.matches(row.metadata, compare_editions=compare_editions)]
        view = ExactStore(self.version, self.vectors[positions],
                          [self.rows[i] for i in positions])
        view._encoder_identity = self._encoder_identity
        view._selection_key = (*self.selection_key, (ruleset, compare_editions))
        return view

    def select_evidence(self, filters: tuple[EvidenceFilter, ...]) -> ExactStore:
        """Pure. Every serving mode and cache uses the same constrained rows."""
        positions = [i for i, row in enumerate(self.rows)
                     if all(f.matches(row.metadata) for f in filters)]
        view = ExactStore(self.version, self.vectors[positions],
                          [self.rows[i] for i in positions])
        view._encoder_identity = self._encoder_identity
        view._selection_key = (*self.selection_key,
                               ("evidence", tuple(f.fingerprint() for f in filters)))
        return view

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def mask(self, *, notebook: str | None, system: str | None,
             sourcebooks: Sequence[str] | None,
             content_only: bool) -> npt.NDArray[np.bool_]:
        """Rows passing the filter. notebook None = the library (rows
        without a notebook), never every notebook; system/sourcebooks None
        = no constraint; [] books = none."""
        keep = np.array([n == notebook for n in self._notebook], dtype=bool)
        if system is not None:
            keep &= self._system == system
        if sourcebooks is not None:
            keep &= np.isin(self._book, list(sourcebooks))
        if content_only:
            keep &= self._content
        return keep

    def search(self, vector: npt.NDArray[np.float32], *, notebook: str | None,
               system: str | None, sourcebooks: Sequence[str] | None,
               content_only: bool, k: int) -> list[Hit]:
        """Exact cosine top-k (rows are unit vectors), stable tie order."""
        idx = np.flatnonzero(self.mask(notebook=notebook, system=system,
                                       sourcebooks=sourcebooks,
                                       content_only=content_only))
        if idx.size == 0:
            return []
        q = np.asarray(vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise IndexFormatError(
                f"query vector dim {q.shape[0]} != index dim {self.dim}")
        sims = self.vectors[idx] @ q
        top = np.argsort(-sims, kind="stable")[:k]
        return [make_hit(self.rows[int(idx[j])], float(sims[j]), "cosine",
                         {"vector": rank})
                for rank, j in enumerate(top, start=1)]

    def count(self, *, notebook: str | None, system: str | None,
              sourcebooks: Sequence[str] | None, content_only: bool) -> int:
        """Pure. Count the same scoped rows without materializing evidence text."""
        return int(np.count_nonzero(self.mask(notebook=notebook, system=system,
            sourcebooks=sourcebooks, content_only=content_only)))

    def lexical_pool(self, *, notebook: str | None, system: str | None,
                     sourcebooks: Sequence[str] | None,
                     content_only: bool) -> tuple[list[dict[str, Any]], list[str]]:
        """(chunk dicts, ids) for the BM25 side — same rows, same ids as
        the vectors, so fusion can never join different corpora."""
        idx = np.flatnonzero(self.mask(notebook=notebook, system=system,
                                       sourcebooks=sourcebooks,
                                       content_only=content_only))
        pool, ids = [], []
        for i in idx:
            row = self.rows[int(i)]
            pool.append({"text": row.text, **deepcopy(row.metadata)})
            ids.append(row.id)
        return pool, ids

    def sourcebooks(self, system: str | None, *,
                    notebook: str | None) -> list[str]:
        """Distinct books of one notebook (None = library) in build order
        (system-filtered)."""
        books = self._book[self.mask(notebook=notebook, system=system,
                                     sourcebooks=None, content_only=False)]
        return list(dict.fromkeys(str(b) for b in books if b is not None))


# ----------------------------------------------------------- read/write
def read_manifest(meta_path: Path) -> dict[str, Any]:
    try:
        manifest: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest must be an object")
    except (OSError, ValueError) as e:
        raise IndexFormatError(
            f"index manifest missing or invalid at {meta_path} "
            f"({type(e).__name__}); build the index first: "
            "basilisk index CHUNKS.jsonl") from None
    return manifest


def build_dir(index_dir: Path, build_id: str) -> Path:
    return index_dir / "builds" / build_id


def write_build(index_dir: Path, rows: Iterable[Row], vectors: npt.NDArray[np.float32],
                *, build_id: str | None = None) -> str:
    """Write one build (not yet active). Returns its id."""
    build_id = build_id or time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    target = build_dir(index_dir, build_id)
    staging = target.with_name(target.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    np.save(staging / VECTORS_FILE, vectors)
    with (staging / CHUNKS_FILE).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"id": row.id, "text": row.text,
                                "metadata": row.metadata},
                               ensure_ascii=False) + "\n")
    os.replace(staging, target)
    return build_id


def load_build(index_dir: Path, build_id: str) -> ExactStore:
    path = build_dir(index_dir, build_id)
    try:
        vectors = np.load(path / VECTORS_FILE)
        rows = []
        with (path / CHUNKS_FILE).open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                rows.append(Row(d["id"], d["text"], d["metadata"]))
    except (OSError, ValueError, KeyError) as e:
        raise IndexFormatError(
            f"index build {build_id} unreadable at {path} "
            f"({type(e).__name__}); rebuild: basilisk index CHUNKS.jsonl") from None
    return ExactStore(build_id, vectors, rows)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def activate(meta_path: Path, manifest: dict[str, Any]) -> None:
    """Make `manifest` (naming its build) the live index, atomically."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_name(meta_path.name + f".{uuid.uuid4().hex[:8]}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    from .cancel import check

    check("index")
    from .lifecycle import check_publication

    check_publication()
    os.replace(tmp, meta_path)
    _sync_directory(meta_path.parent)


def prune_builds(index_dir: Path, keep: Sequence[str]) -> None:
    """Delete builds other than `keep` (the live one and maybe its
    predecessor). Never raises: an old build left on disk is harmless."""
    root = index_dir / "builds"
    if not root.is_dir():
        return
    for path in root.iterdir():
        if path.name not in keep:
            shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------- process-wide cache
_lock = threading.Lock()
_loaded: dict[str, ExactStore] = {}
# Parsed manifests keyed by (path, mtime_ns): the query path must not
# re-parse the (now larger) manifest on every request. One entry: one live
# index per process, like _loaded.
_manifests: dict[tuple[str, int], dict[str, Any]] = {}


def read_manifest_cached(meta_path: Path) -> dict[str, Any]:
    """read_manifest() memoized by (path, mtime_ns). Not for error paths."""
    try:
        mtime_ns = meta_path.stat().st_mtime_ns
    except OSError:
        return read_manifest(meta_path)  # raises the usual IndexFormatError
    key = (str(meta_path), mtime_ns)
    with _lock:
        manifest = _manifests.get(key)
    if manifest is not None:
        return manifest
    manifest = read_manifest(meta_path)
    with _lock:
        _manifests.clear()  # one live manifest per process
        _manifests[key] = manifest
    return manifest


def open_store(index_dir: Path, meta_path: Path,
               expected_model: str | None = None,
               expected_revision: str | None = None) -> ExactStore:
    """The live build, loaded once per process and per build id.

    Raises IndexFormatError when there is no index, an older format, or
    a build made with another encoder (its vectors live in another space:
    every cosine would be garbage, so fail instead of serving it).
    """
    manifest = read_manifest_cached(meta_path)
    if manifest.get("format") != MANIFEST_FORMAT:
        raise IndexFormatError(
            f"index at {meta_path} is format {manifest.get('format', 1)}, "
            f"this core reads format {MANIFEST_FORMAT}: run `basilisk index "
            "--migrate` (keeps the vectors) or rebuild with `basilisk index`")
    if expected_model and manifest.get("model") != expected_model:
        raise IndexFormatError(
            f"index built with {manifest.get('model')!r}, settings use "
            f"{expected_model!r}: rebuild the index or set "
            "BASILISK_EMBEDDING_MODEL to the index model")
    from .embedding import validate_manifest_embedding

    protocol = validate_manifest_embedding(manifest, expected_model=expected_model,
                                           expected_revision=expected_revision)
    build_id = str(manifest["build"])
    key = f"{index_dir}::{build_id}"
    with _lock:
        store = _loaded.get(key)
        if store is None:
            from .snapshots import verify_files

            verify_files(index_dir, manifest)
            store = load_build(index_dir, build_id)
            _loaded.clear()  # one live build per process
            _loaded[key] = store
        model = manifest.get("model")
        identity = ((model, protocol.revision if protocol is not None else None)
                    if isinstance(model, str) else None)
        if store._encoder_identity is not None and store._encoder_identity != identity:
            raise IndexFormatError("cached build embedding identity changed without a new build")
        store._encoder_identity = identity
    if store.dim != manifest.get("dim", store.dim):
        raise IndexFormatError(
            f"build {build_id}: dim {store.dim} != manifest "
            f"{manifest.get('dim')}")
    chunk_ids = manifest.get("chunk_ids")
    if chunk_ids is not None and len(chunk_ids) != len(store.rows):
        raise IndexFormatError(
            f"build {build_id}: manifest lists {len(chunk_ids)} chunk ids, "
            f"the build has {len(store.rows)} rows; rebuild: "
            "basilisk index CHUNKS.jsonl")
    return store


def clear_cache() -> None:
    with _lock:
        _loaded.clear()
        _manifests.clear()
