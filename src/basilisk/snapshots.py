"""Local operator recovery for one format2 store; no serving pipeline fork."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from . import cancel, lifecycle
from .embedding import validate_manifest_embedding
from .settings import get_settings
from .store import (
    CHUNKS_FILE,
    VECTORS_FILE,
    ExactStore,
    IndexFormatError,
    Row,
    _sync_directory,
    activate,
    build_dir,
    clear_cache,
    load_build,
    read_manifest,
    write_build,
)

ARCHIVE = "manifest.json"
_FILES = (VECTORS_FILE, CHUNKS_FILE)
PROTECTED = ".sealed"
_EXTRA = {"build_files", "source_groups", "replay_probes", "ledger_required"}


def base_manifest(value: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the established live-pointer schema; recovery facts live beside it."""
    return {key: item for key, item in value.items() if key not in _EXTRA}


def resolve_manifest(index_dir: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    if value.get("build_files") is not None:
        result = dict(value)
    else:
        build = _build(value.get("build"))
        catalog = index_dir / "manifests" / (build + ".json")
        archive = build_dir(index_dir, build) / ARCHIVE
        path = catalog if catalog.exists() else archive
        if path.exists():
            result = read_manifest(path)
            if any(result.get(key) != item for key, item in base_manifest(value).items()):
                raise IndexFormatError("active pointer differs from its sealed manifest")
        elif (index_dir / PROTECTED).exists():
            raise IndexFormatError("protected snapshot manifest is unavailable")
        else:
            return dict(value)
    if (result.get("ledger_required") is not True
            or not isinstance(result.get("build_files"), dict)
            or not isinstance(result.get("source_groups"), list)
            or not isinstance(result.get("replay_probes"), list)):
        raise IndexFormatError("sealed snapshot metadata is incomplete")
    _signature(result["source_groups"], result.get("chunk_ids"), {"sources": {}})
    if result.get("ledger_required") and not (index_dir / "source-access.json").exists():
        raise IndexFormatError("current source-access ledger is required for recovery")
    return result


def _catalog(index_dir: Path, value: Mapping[str, Any]) -> None:
    root = index_dir / "manifests"
    root.mkdir(mode=0o700, exist_ok=True)
    path = root / (_build(value.get("build")) + ".json")
    if path.exists():
        if read_manifest(path) != value:
            raise IndexFormatError("snapshot catalog is immutable")
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(dict(value), handle, ensure_ascii=False, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.chmod(0o600)
    os.replace(tmp, path)
    _sync_directory(root)



def _build(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise IndexFormatError("invalid snapshot build identity")
    return value


def digest(path: Path) -> str:
    value = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                value.update(block)
    except OSError:
        raise IndexFormatError("snapshot data is unavailable") from None
    return value.hexdigest()


def verify_files(index_dir: Path, manifest: Mapping[str, Any], *, rows_only: bool = False,
                 root: Path | None = None) -> None:
    """Verify declared build bytes; legacy manifests remain readable."""
    manifest = resolve_manifest(index_dir, manifest)
    declared = manifest.get("build_files")
    if declared is None:
        return
    if not isinstance(declared, dict) or set(declared) != set(_FILES):
        raise IndexFormatError("invalid snapshot integrity declaration")
    root = root or build_dir(index_dir, _build(manifest.get("build")))
    for filename in ((CHUNKS_FILE,) if rows_only else _FILES):
        expected = declared[filename]
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise IndexFormatError("invalid snapshot checksum")
        if digest(root / filename) != expected:
            raise IndexFormatError("snapshot checksum mismatch")


def _probes(store: ExactStore) -> list[dict[str, Any]]:
    samples = []
    for position in np.unique(np.linspace(0, len(store.rows) - 1,
                                         min(8, len(store.rows)), dtype=int)):
        vector = store.vectors[int(position)]
        order = np.argsort(-(store.vectors @ vector), kind="stable")[:10]
        samples.append({"query": vector.tolist(),
                        "ids": [store.rows[int(i)].id for i in order]})
    return samples


def seal_manifest(index_dir: Path, manifest: Mapping[str, Any],
                  loaded: ExactStore | None = None) -> dict[str, Any]:
    """Persist build manifest/checksums before the live pointer can name it."""
    value = deepcopy(dict(manifest))
    root = build_dir(index_dir, _build(value.get("build")))
    value["build_files"] = {name: digest(root / name) for name in _FILES}
    loaded = loaded or load_build(index_dir, str(value["build"]))
    value["replay_probes"] = _probes(loaded)
    value["source_groups"] = _groups(loaded.rows)
    value["ledger_required"] = True
    value["chunk_ids"] = [row.id for row in loaded.rows]
    for name in _FILES:
        with (root / name).open("rb") as handle:
            os.fsync(handle.fileno())
    target = root / ARCHIVE
    if target.exists():
        if read_manifest(target) != value:
            raise IndexFormatError("snapshot archive is immutable")
        _sync_directory(root)
        _sync_directory(root.parent)
        _catalog(index_dir, value)
        return value
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)
    _sync_directory(root)
    _sync_directory(root.parent)
    _catalog(index_dir, value)
    return value


def _rows(manifest: Mapping[str, Any], root: Path | None = None) -> list[Row]:
    verify_files(get_settings().index_dir, manifest, rows_only=True, root=root)
    root = root or build_dir(get_settings().index_dir, _build(manifest.get("build")))
    try:
        with (root / CHUNKS_FILE).open(encoding="utf-8") as handle:
            values = [json.loads(line) for line in handle]
        rows = [Row(item["id"], item["text"], item["metadata"]) for item in values]
        if len(rows) != manifest["count"] or (
                manifest.get("chunk_ids") is not None
                and [row.id for row in rows] != manifest["chunk_ids"]):
            raise ValueError("count/identity mismatch")
    except (OSError, ValueError, KeyError, TypeError):
        raise IndexFormatError("snapshot rows are invalid") from None
    return rows


def _current(expected_build: str) -> dict[str, Any]:
    cancel.check("snapshot")
    value = resolve_manifest(get_settings().index_dir, read_manifest(get_settings().meta_path))
    if _build(value.get("build")) != _build(expected_build):
        raise IndexFormatError("active index changed; inspect it before retrying")
    validate_manifest_embedding(value, expected_model=get_settings().embedding_model,
                                expected_revision=get_settings().embedding_revision)
    if value.get("model") != get_settings().embedding_model:
        raise IndexFormatError("snapshot model differs from the configured encoder")
    return value


def _archive(build: str) -> tuple[dict[str, Any], Path]:
    build = _build(build)
    root = get_settings().index_dir / "checkpoints" / build
    if not root.exists():
        root = build_dir(get_settings().index_dir, build)
    value = read_manifest(root / ARCHIVE)
    if value.get("build") != build or value.get("format") != 2 or value.get("build_files") is None:
        raise IndexFormatError("a sealed format2 snapshot is required")
    validate_manifest_embedding(value, expected_model=get_settings().embedding_model,
                                expected_revision=get_settings().embedding_revision)
    if value.get("model") != get_settings().embedding_model:
        raise IndexFormatError("snapshot model differs from the configured encoder")
    return value, root


def _identity(rows: list[Row]) -> str:
    value = [[row.id, row.text, row.metadata] for row in rows]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _groups(rows: list[Row]) -> list[dict[str, Any]]:
    groups: dict[str, tuple[dict[str, Any], list[Row]]] = {}
    for row in rows:
        metadata = {key: row.metadata.get(key) for key in
                    ("sourcebook", "workspace", "notebook")}
        metadata["access_revision"] = row.metadata.get("access_revision", 0)
        key = json.dumps(metadata, sort_keys=True)
        groups.setdefault(key, (metadata, []))[1].append(row)
    return [{"metadata": metadata, "identity": _identity(items),
             "chunk_ids": [row.id for row in items]}
            for _, (metadata, items) in sorted(groups.items())]


def _signature(groups: Any, ordered: Any, state: Mapping[str, Any]) -> tuple[str, set[str]]:
    try:
        if not isinstance(groups, list) or not isinstance(ordered, list):
            raise ValueError("missing source identities")
        all_ids, visible, sources, values = [], set(), set(), []
        for group in groups:
            metadata, identity, ids = group["metadata"], group["identity"], group["chunk_ids"]
            if (not isinstance(metadata, dict) or not isinstance(ids, list)
                    or not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity)
                    or any(not isinstance(value, str) for value in ids)):
                raise ValueError("bad source identity")
            all_ids.extend(ids)
            if lifecycle.visible(metadata, state):
                visible.update(ids)
                sources.add(metadata["sourcebook"])
                values.append([metadata, identity])
        if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(ordered):
            raise ValueError("source coverage mismatch")
        payload = [sorted(values, key=lambda value: json.dumps(value, sort_keys=True)),
                   [chunk_id for chunk_id in ordered if chunk_id in visible]]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), sources
    except (KeyError, TypeError, ValueError):
        raise IndexFormatError("snapshot source identities are invalid") from None


def _visible_manifest(value: Mapping[str, Any], sources: set[str]) -> dict[str, Any]:
    result = dict(value)
    for key in ("documents", "languages", "public_corpora"):
        if key in result:
            result[key] = {name: item for name, item in result[key].items() if name in sources}
    return result


def _current_corpus(current: Mapping[str, Any], target: Mapping[str, Any], *,
                    replay: bool = False, root: Path | None = None) -> list[Row]:
    target_rows = _rows(target, root)
    state = lifecycle.read_state()
    rows = [row for row in target_rows if lifecycle.visible(row.metadata, state)]
    if not replay and len(rows) != len(target_rows):
        raise IndexFormatError("snapshot contains revoked source versions; replay it first")
    if current.get("source_groups") is not None:
        expected, _ = _signature(current["source_groups"], current["chunk_ids"], state)
    else:  # A legacy build must be checkpointed while its live rows still exist.
        current_rows = _rows(current)
        expected, _ = _signature(_groups(current_rows), [r.id for r in current_rows], state)
    actual, sources = _signature(_groups(rows), [r.id for r in rows], state)
    if expected != actual:
        raise IndexFormatError("cutover requires identical versioned corpus and metadata")
    current = _visible_manifest(current, sources)
    target = _visible_manifest(target, sources)
    fields = ("model", "dim", "books", "documents", "languages", "public_corpora",
              "adapters", "parser", "chunker", "embedding", "chunk_schema", "index_manifest_id")
    if any(current.get(key) != target.get(key) for key in fields):
        raise IndexFormatError("cutover requires identical source and model provenance")
    return rows


def _retain(root: Path, destination: Path, manifest: Mapping[str, Any]) -> None:
    """Copy a sealed build independently of live-build garbage collection."""
    if destination.exists():
        if read_manifest(destination / ARCHIVE) != manifest:
            raise IndexFormatError("retained checkpoint is immutable")
        verify_files(get_settings().index_dir, manifest, root=destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = destination.with_name(destination.name + ".tmp-" + uuid4().hex)
    staging.mkdir(mode=0o700)
    try:
        for name in (*_FILES, ARCHIVE):
            shutil.copyfile(root / name, staging / name)
            (staging / name).chmod(0o600)
            with (staging / name).open("rb") as handle:
                os.fsync(handle.fileno())
        _sync_directory(staging)
        verify_files(get_settings().index_dir, manifest, root=staging)
        os.replace(staging, destination)
        _sync_directory(destination.parent)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def checkpoint(*, expected_build: str) -> str:
    """Seal an existing legacy build without changing its active identity."""
    from .index import _write_lock

    settings = get_settings()
    with _write_lock(settings.index_dir):
        current = _current(expected_build)
        verify_files(settings.index_dir, current)
        _current_corpus(current, current, replay=True)
        ledger = settings.index_dir / "source-access.json"
        if not ledger.exists():
            initial_state = lifecycle.read_state()
            with ledger.open("x", encoding="utf-8") as handle:
                json.dump(initial_state, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            ledger.chmod(0o600)
            _sync_directory(settings.index_dir)
        sealed = seal_manifest(settings.index_dir, current)
        cancel.check("checkpoint")
        _retain(build_dir(settings.index_dir, expected_build),
                settings.index_dir / "checkpoints" / _build(expected_build), sealed)
        marker = settings.index_dir / PROTECTED
        with marker.open("w", encoding="utf-8") as handle:
            handle.write("1\n")
            handle.flush()
            os.fsync(handle.fileno())
        _sync_directory(settings.index_dir)
        activate(settings.meta_path, base_manifest(sealed))
        clear_cache()
    return expected_build


def stage_replay(build: str, *, expected_build: str) -> str:
    """Re-encode archived chunks; stage without switching the active pointer.

    The shared process/file writer lock is held through replay. Readers keep
    their immutable build; other writers wait rather than overwrite a corpus.
    """
    from .embedding import encoder_scope
    from .index import _content_hash, _corpus_revision, _unit_rows, _write_lock, load_encoder

    settings = get_settings()
    with _write_lock(settings.index_dir):
        current = _current(expected_build)
        source, source_root = _archive(build)
        rows = _current_corpus(current, source, replay=True, root=source_root)
        if rows:
            with encoder_scope(settings):
                encode, _ = load_encoder(settings.embedding_model)
            vectors = _unit_rows(np.asarray(encode([row.text for row in rows]), dtype=np.float32))
        else:
            vectors = np.empty((0, int(source["dim"])), dtype=np.float32)
        if vectors.shape != (len(rows), source["dim"]) or not np.isfinite(vectors).all():
            raise IndexFormatError("replay encoder returned invalid vectors")
        if rows and not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise IndexFormatError("replay encoder returned non-unit vectors")
        probes = source.get("replay_probes")
        try:
            verify_files(settings.index_dir, source, root=source_root)
            original_vectors = np.load(source_root / VECTORS_FILE)
            original_rows = _rows(source, source_root)
            eligible = {row.id for row in rows}
            positions = [i for i, row in enumerate(original_rows) if row.id in eligible]
            probes = _probes(ExactStore("probe", original_vectors[positions], rows))
        except (IndexFormatError, OSError, ValueError):
            pass  # Stored probes remain usable when source vectors are also lost.

        if not isinstance(probes, list) or (rows and not probes):
            raise IndexFormatError("snapshot retrieval probes are missing")
        overlaps = []
        eligible_ids = {row.id for row in rows}
        try:
            for probe in probes:
                vector = np.asarray(probe["query"], dtype=np.float32)
                if vector.shape != (vectors.shape[1],) or not np.isfinite(vector).all():
                    raise ValueError("invalid probe")
                expected = set(probe["ids"]) & eligible_ids
                if not expected:
                    continue
                order = np.argsort(-(vectors @ vector), kind="stable")[:len(expected)]
                ids = {rows[int(i)].id for i in order}
                overlaps.append(len(ids & expected) / len(expected))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            raise IndexFormatError("snapshot retrieval probes are invalid") from None
        if rows and not overlaps:
            raise IndexFormatError("no retained-source retrieval probes are available")
        if overlaps and min(overlaps) < .95:
            raise IndexFormatError("replayed retrieval sample overlap is below0.95")
        cancel.check("replay")
        _current_corpus(_current(expected_build), source, replay=True, root=source_root)
        target = write_build(settings.index_dir, rows, vectors)
        candidate = deepcopy(_visible_manifest(source,
            {row.metadata["sourcebook"] for row in rows}))
        candidate.update(build=target, count=len(rows), chunk_ids=[row.id for row in rows],
            content_hash=_content_hash(rows), corpus_revision=_corpus_revision(rows),
            built_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source="snapshot-replay")
        candidate.pop("build_files", None)
        candidate.pop("replay_probes", None)
        check = load_build(settings.index_dir, target)
        seal_manifest(settings.index_dir, candidate, check)
        cancel.check("replay")
        return target


def activate_checkpoint(build: str, *, expected_build: str) -> str:
    """Compare the active identity under the writer lock, then switch once."""
    from .index import _write_lock

    settings = get_settings()
    with _write_lock(settings.index_dir):
        current = _current(expected_build)
        target, root = _archive(build)
        verify_files(settings.index_dir, target, root=root)
        _current_corpus(current, target, root=root)
        live_root = build_dir(settings.index_dir, _build(build))
        if root != live_root and not live_root.exists():
            _retain(root, live_root, target)
        verify_files(settings.index_dir, target)
        check = load_build(settings.index_dir, build)
        if check.dim != target.get("dim"):
            raise IndexFormatError("snapshot vector dimension mismatch")
        cancel.check("cutover")
        activate(settings.meta_path, base_manifest(target))
        clear_cache()
    return build
