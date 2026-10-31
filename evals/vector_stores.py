#!/usr/bin/env python3
"""Opt-in local vector-store comparison; never selects a production store.

Prepare a private fixture once, then run each backend in a fresh process.
Optional benchmark dependencies are deliberately outside runtime uv.lock:
chromadb==1.5.9 and psycopg[binary]==3.3.6. Qdrant uses existing httpx.
Only loopback endpoints are accepted. Reports contain numbers, not passages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import queue
import resource
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

import numpy as np
import psutil

from basilisk import retrieve
from basilisk.evidence import EvidenceFilter, SourceVersion
from basilisk.rulesets import RulesetRef
from basilisk.store import ExactStore, Row, activate, make_hit, open_store, write_build

DAY = date(2026, 10, 31).toordinal()
COLLECTION = "basilisk_benchmark"


@dataclass(frozen=True)
class Scope:
    """Private fixture grant; no caller can remove the workspace predicate."""

    workspace: str = "alpha"
    notebook: str = "rules"
    system: str = "dnd-5e"
    sources: tuple[str, ...] | None = None
    visibility: tuple[str, ...] | None = ("public",)
    edition: str = "2014"
    version: str | None = None
    day: int = DAY
    content_only: bool = True

    def equalities(self):
        return {
            "workspace": self.workspace,
            "notebook": self.notebook,
            "system": self.system,
            "edition": self.edition,
            "date_valid": True,
            **({"content": True} if self.content_only else {}),
            **({"source_version": self.version} if self.version is not None else {}),
        }

    def memberships(self):
        return {
            k: v
            for k, v in (("sourcebook", self.sources), ("visibility", self.visibility))
            if v is not None
        }

    def empty(self):
        return any(not values for values in self.memberships().values())

    def evidence(self):
        versions = (
            (SourceVersion(source_id="srd51", version=self.version),)
            if self.version is not None
            else None
        )
        return EvidenceFilter(
            visibility=self.visibility,
            versions=versions,
            ruleset=RulesetRef(system=self.system, edition=self.edition),
            as_of=date.fromordinal(self.day),
        )


def normalized(row: Row, ordinal: int):
    """Pure. Precompute only filter facts, retaining original metadata intact."""
    meta = row.metadata
    try:
        start = (
            date.fromisoformat(meta["valid_from"]).toordinal()
            if meta.get("valid_from") is not None
            else 1
        )
        end = (
            date.fromisoformat(meta["valid_until"]).toordinal()
            if meta.get("valid_until") is not None
            else 3652059
        )
        valid = start <= end
    except (ValueError, TypeError):
        start, end, valid = 1, 3652059, False
    return {
        key: str(meta.get(key) or "")
        for key in ("workspace", "notebook", "system", "sourcebook", "edition", "visibility")
    } | {
        "source_version": meta.get("source_version") or meta.get("doc_sha256") or "",
        "content": meta.get("page_type", "Content") == "Content",
        "from_day": start,
        "until_day": end,
        "date_valid": valid,
        "ordinal": ordinal,
    }


def chroma_where(scope):
    terms = [{key: {"$eq": value}} for key, value in scope.equalities().items()]
    terms += [{key: {"$in": list(values)}} for key, values in scope.memberships().items()]
    terms += [{"from_day": {"$lte": scope.day}}, {"until_day": {"$gte": scope.day}}]
    return {"$and": terms}


def qdrant_where(scope):
    terms = [{"key": key, "match": {"value": value}} for key, value in scope.equalities().items()]
    terms += [
        {"key": key, "match": {"any": list(values)}} for key, values in scope.memberships().items()
    ]
    terms += [
        {"key": "from_day", "range": {"lte": scope.day}},
        {"key": "until_day", "range": {"gte": scope.day}},
    ]
    return {"must": terms}


def pg_where(scope):
    # Column names are constants from Scope; values are always parameters.
    terms, params = [], []
    for key, value in scope.equalities().items():
        terms.append(f"{key} = %s")
        params.append(value)
    for key, values in scope.memberships().items():
        terms.append(f"{key} = ANY(%s)")
        params.append(list(values))
    terms.extend(("from_day <= %s", "until_day >= %s"))
    return " AND ".join(terms), [*params, scope.day, scope.day]


def hits(rows, scores):
    return [
        make_hit(row, float(score), "cosine", {"vector": i})
        for i, (row, score) in enumerate(zip(rows, scores, strict=True), 1)
    ]


class Exact:
    def __init__(self, root, rows, vectors):
        self.path = root / "exact"
        self.rows, self.vectors = rows, vectors
        self.build = write_build(self.path, rows, vectors)
        activate(self.path / "meta.json",
                 {"format": 2, "build": self.build, "dim": int(vectors.shape[1])})
        self.store = open_store(self.path, self.path / "meta.json")

    def view(self, scope):
        return self.store.select_workspace(scope.workspace).select_evidence((scope.evidence(),))

    def dense(self, scope, vector, k):
        return self.view(scope).search(
            vector,
            notebook=scope.notebook,
            system=scope.system,
            sourcebooks=scope.sources,
            content_only=scope.content_only,
            k=k,
        )

    def pool(self, scope):
        view = self.view(scope)
        return [
            row
            for row in view.rows
            if row.metadata.get("notebook") == scope.notebook
            and row.metadata.get("system") == scope.system
            and (scope.sources is None or row.metadata["sourcebook"] in scope.sources)
            and (not scope.content_only or row.metadata.get("page_type", "Content") == "Content")
        ]

    def delete(self):
        positions = [
            i
            for i, row in enumerate(self.store.rows)
            if not (
                row.metadata.get("workspace") == "alpha"
                and row.metadata.get("sourcebook") == "srd51"
            )
        ]
        old = self.store
        self.build = write_build(
            self.path, [old.rows[i] for i in positions], old.vectors[positions]
        )
        activate(self.path / "meta.json", {"format": 2, "build": self.build, "dim": old.dim})
        self.store = open_store(self.path, self.path / "meta.json")

    def reopen(self):
        self.store = open_store(self.path, self.path / "meta.json")

    def details(self):
        return {"kind": "format2 loaded numpy exact", "ann": False}


class Chroma:
    def __init__(self, root, rows, vectors):
        import chromadb
        from chromadb.config import Settings

        self.client = chromadb.PersistentClient(
            str(root / "chroma"), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.create_collection(
            COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        for start in range(0, len(rows), 256):
            end = min(start + 256, len(rows))
            self.collection.add(
                ids=[r.id for r in rows[start:end]],
                embeddings=vectors[start:end].tolist(),
                documents=[r.text for r in rows[start:end]],
                metadatas=[
                    normalized(rows[i], i) | {"original": json.dumps(rows[i].metadata)}
                    for i in range(start, end)
                ],
            )

    def get(self, scope, embeddings=False):
        if scope.empty():
            return [], np.empty((0, 0), dtype=np.float32)
        include = ["documents", "metadatas"] + (["embeddings"] if embeddings else [])
        data = self.collection.get(where=chroma_where(scope), include=include)
        positions = sorted(range(len(data["ids"])), key=lambda i: data["metadatas"][i]["ordinal"])
        rows = [
            Row(data["ids"][i], data["documents"][i], json.loads(data["metadatas"][i]["original"]))
            for i in positions
        ]
        vectors = (
            np.asarray([data["embeddings"][i] for i in positions], dtype=np.float32)
            if embeddings
            else np.empty((0, 0), dtype=np.float32)
        )
        return rows, vectors

    def dense(self, scope, vector, k):
        rows, vectors = self.get(scope, True)
        if not rows:
            return []
        scores = vectors @ vector
        top = np.argsort(-scores, kind="stable")[:k]
        return hits([rows[int(i)] for i in top], scores[top])

    def pool(self, scope):
        return self.get(scope)[0]

    def delete(self):
        self.collection.delete(
            where={"$and": [{"workspace": {"$eq": "alpha"}}, {"sourcebook": {"$eq": "srd51"}}]}
        )

    def reopen(self):
        self.collection = self.client.get_collection(COLLECTION, embedding_function=None)

    def details(self):
        import chromadb

        return {
            "version": chromadb.__version__,
            "kind": "PersistentClient.get + numpy exact",
            "ann": False,
            "unused_hnsw_storage": True,
        }


class Qdrant:
    def __init__(self, root, rows, vectors):
        import httpx

        url = os.environ["BASILISK_BENCH_QDRANT"]
        if urlparse(url).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("benchmark endpoint must be loopback")
        self.client = httpx.Client(base_url=url, timeout=60, trust_env=False)
        self.call(
            "PUT",
            f"/collections/{COLLECTION}",
            json={
                "vectors": {"size": int(vectors.shape[1]), "distance": "Cosine"},
                "hnsw_config": {"m": 0},
            },
        )
        for key in (
            "workspace",
            "notebook",
            "system",
            "sourcebook",
            "edition",
            "visibility",
            "source_version",
        ):
            self.call(
                "PUT",
                f"/collections/{COLLECTION}/index?wait=true",
                json={"field_name": key, "field_schema": "keyword"},
            )
        for key, kind in (
            ("date_valid", "bool"),
            ("content", "bool"),
            ("from_day", "integer"),
            ("until_day", "integer"),
        ):
            self.call(
                "PUT",
                f"/collections/{COLLECTION}/index?wait=true",
                json={"field_name": key, "field_schema": kind},
            )
        for start in range(0, len(rows), 128):
            end = min(start + 128, len(rows))
            self.call(
                "PUT",
                f"/collections/{COLLECTION}/points?wait=true",
                json={
                    "points": [
                        {
                            "id": i,
                            "vector": vectors[i].tolist(),
                            "payload": normalized(rows[i], i)
                            | {
                                "original": json.dumps(rows[i].metadata),
                                "text": rows[i].text,
                                "chunk_id": rows[i].id,
                            },
                        }
                        for i in range(start, end)
                    ]
                },
            )

    def call(self, method, path, **kwargs):
        response = self.client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def row(point):
        payload = point["payload"]
        return Row(payload["chunk_id"], payload["text"], json.loads(payload["original"]))

    def dense(self, scope, vector, k):
        if scope.empty():
            return []
        points = self.call(
            "POST",
            f"/collections/{COLLECTION}/points/query",
            json={
                "query": vector.tolist(),
                "filter": qdrant_where(scope),
                "limit": k,
                "params": {"exact": True},
                "with_payload": True,
            },
        )["result"]["points"]
        return hits([self.row(p) for p in points], [p["score"] for p in points])

    def pool(self, scope):
        if scope.empty():
            return []
        points, offset = [], None
        while True:
            result = self.call(
                "POST",
                f"/collections/{COLLECTION}/points/scroll",
                json={
                    "filter": qdrant_where(scope),
                    "limit": 256,
                    "offset": offset,
                    "with_payload": True,
                    "with_vector": False,
                },
            )["result"]
            points.extend(result["points"])
            offset = result["next_page_offset"]
            if offset is None:
                break
        return [self.row(p) for p in sorted(points, key=lambda p: p["id"])]

    def delete(self):
        self.call(
            "POST",
            f"/collections/{COLLECTION}/points/delete?wait=true",
            json={
                "filter": {
                    "must": [
                        {"key": "workspace", "match": {"value": "alpha"}},
                        {"key": "sourcebook", "match": {"value": "srd51"}},
                    ]
                }
            },
        )

    def reopen(self):
        self.call("GET", f"/collections/{COLLECTION}")

    def details(self):
        return {
            "version": self.call("GET", "/")["version"],
            "ann": False,
            "kind": "server exact query; shared core BM25/RRF",
            "payload_indexes": 11,
        }


def loopback_options(options):
    """Pure. Explicit hostaddr prevents PGHOSTADDR/service routing overrides."""
    host = options.get("host")
    if host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("benchmark endpoint must be loopback")
    address = options.get("hostaddr")
    if address is not None and address not in ("127.0.0.1", "::1"):
        raise ValueError("benchmark hostaddr must be loopback")
    return options | {"hostaddr": address or ("::1" if host == "::1" else "127.0.0.1")}


def local_dsn():
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    return make_conninfo(**loopback_options(
        conninfo_to_dict(os.environ["BASILISK_BENCH_PG_DSN"])))


class Pgvector:
    def __init__(self, root, rows, vectors):
        import psycopg
        from psycopg.types.json import Jsonb

        self.dsn = local_dsn()
        self._idle = queue.LifoQueue(maxsize=16)
        self.slots = threading.BoundedSemaphore(16)
        with self.connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute("""CREATE TABLE basilisk_benchmark (
                ordinal bigint PRIMARY KEY, chunk_id text, text text, original jsonb,
                workspace text, notebook text, system text, sourcebook text, edition text,
                visibility text, source_version text, content bool, date_valid bool,
                from_day int, until_day int, embedding vector(384))""")
            with conn.cursor().copy("COPY basilisk_benchmark FROM STDIN") as copy:
                for i, row in enumerate(rows):
                    payload = normalized(row, i)
                    copy.write_row(
                        (
                            i,
                            row.id,
                            row.text,
                            Jsonb(row.metadata),
                            *(
                                payload[key]
                                for key in (
                                    "workspace",
                                    "notebook",
                                    "system",
                                    "sourcebook",
                                    "edition",
                                    "visibility",
                                    "source_version",
                                    "content",
                                    "date_valid",
                                    "from_day",
                                    "until_day",
                                )
                            ),
                            self.vector(vectors[i]),
                        )
                    )
            conn.execute("""CREATE INDEX bench_scope ON basilisk_benchmark
                (workspace, notebook, system, edition, visibility, sourcebook, source_version)""")
            conn.execute("ANALYZE basilisk_benchmark")
        self.psycopg_version = psycopg.__version__

    @contextmanager
    def connect(self):
        import psycopg

        # Match HTTP keep-alive: bounded reusable connections, never keys in logs.
        with self.slots:
            try:
                connection = self._idle.get_nowait()
            except queue.Empty:
                connection = psycopg.connect(self.dsn, connect_timeout=10, autocommit=True)
            try:
                yield connection
            finally:
                self._idle.put(connection)

    @staticmethod
    def vector(vector):
        return "[" + ",".join(str(float(x)) for x in vector) + "]"

    def dense(self, scope, vector, k):
        where, params = pg_where(scope)
        with self.connect() as conn:
            statement = (
                "SELECT chunk_id, text, original, "  # noqa: S608
                "1 - (embedding <=> %s::vector) AS score FROM basilisk_benchmark WHERE "
                + where
                + " ORDER BY embedding <=> %s::vector, ordinal LIMIT %s"
            )
            data = conn.execute(
                statement, [self.vector(vector), *params, self.vector(vector), k]
            ).fetchall()
        return hits([Row(*row[:3]) for row in data], [row[3] for row in data])

    def pool(self, scope):
        where, params = pg_where(scope)
        with self.connect() as conn:
            statement = (
                "SELECT chunk_id, text, original FROM basilisk_benchmark WHERE "  # noqa: S608
                + where
                + " ORDER BY ordinal"
            )
            data = conn.execute(statement, params).fetchall()
        return [Row(*row) for row in data]

    def delete(self):
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM basilisk_benchmark WHERE workspace=%s AND sourcebook=%s",
                ("alpha", "srd51"),
            )

    def reopen(self):
        with self.connect() as conn:
            conn.execute("SELECT count(*) FROM basilisk_benchmark").fetchone()

    def details(self):
        with self.connect() as conn:
            return {
                "version": conn.execute("SHOW server_version").fetchone()[0],
                "extension": conn.execute(
                    "SELECT extversion FROM pg_extension WHERE extname='vector'"
                ).fetchone()[0],
                "client": self.psycopg_version,
                "ann": False,
                "kind": "exact cosine SQL; shared core BM25/RRF; bounded reusable pool16",
            }


class Bridge:
    """Benchmark-only duck type; reuse the actual core BM25/RRF implementation."""

    def __init__(self, backend, scope, generation):
        self.backend, self.scope = backend, scope
        self.version = f"benchmark-{generation}"
        self.selection_key = (json.dumps(asdict(scope), sort_keys=True), type(backend).__name__)

    def search(self, vector, *, notebook, system, sourcebooks, content_only, k):
        scope = replace(
            self.scope,
            notebook=notebook,
            system=system,
            sources=None if sourcebooks is None else tuple(sourcebooks),
            content_only=content_only,
        )
        return self.backend.dense(scope, vector, k)

    def lexical_pool(self, *, notebook, system, sourcebooks, content_only):
        scope = replace(
            self.scope,
            notebook=notebook,
            system=system,
            sources=None if sourcebooks is None else tuple(sourcebooks),
            content_only=content_only,
        )
        rows = self.backend.pool(scope)
        return [{"text": row.text, **row.metadata} for row in rows], [row.id for row in rows]


def latency(values):
    values = sorted(values)
    return {
        "p50_ms": statistics.median(values),
        "p95_ms": values[math.ceil(len(values) * 0.95) - 1],
        "samples": len(values),
    }


def scopes():
    base = Scope()
    return [
        base,
        replace(base, workspace="beta"),
        replace(base, sources=()),
        replace(base, sources=("unknown",)),
        replace(base, workspace="foreign"),
        replace(base, notebook="foreign"),
        replace(base, system="foreign"),
        replace(base, visibility=()),
        replace(base, visibility=("dm",)),
        replace(base, edition="2024"),
        replace(base, edition="unknown"),
        replace(base, day=date(2000, 1, 1).toordinal()),
        replace(base, version="v2"),
        replace(base, version="unknown"),
        replace(base, content_only=False),
        replace(base, visibility=None, sources=("srd51",)),
    ]


def prepare(path):
    path.mkdir(parents=True, exist_ok=False)
    original = retrieve.open_index()
    rows = []
    for workspace in ("alpha", "beta"):
        for i, row in enumerate(original.rows):
            meta = row.metadata | {
                "workspace": workspace,
                "notebook": "rules",
                "visibility": "dm" if i % 7 == 0 else "public",
                "edition": "2024" if i % 5 == 0 else "2014",
                "source_version": "v2" if i % 11 == 0 else "v1",
                "valid_from": "2020-01-01",
                "valid_until": "2025-01-01" if i % 13 == 0 else None,
            }
            if i % 97 == 0:
                meta["edition"] = None
            if i % 107 == 0:
                meta.pop("source_version", None)
                meta.pop("doc_sha256", None)
            if i % 109 == 0:
                meta["valid_from"] = "invalid"
            rows.append(Row(str(len(rows)), row.text, meta))
    vectors = np.concatenate([original.vectors, original.vectors])
    np.save(path / "vectors.npy", vectors)
    (path / "rows.json").write_text(json.dumps([asdict(row) for row in rows]))
    entries = json.loads(Path(__file__).with_name("golden_qa.json").read_text())
    entries = [e for e in entries if e.get("needles") and e.get("expected_behavior") != "abstain"]
    queries = [retrieve._retrieval_text(e["query"], e["system"], "vector") for e in entries]
    from basilisk.index import load_encoder

    _, encode = load_encoder()
    np.save(path / "queries.npy", np.asarray(encode(queries), dtype=np.float32))
    (path / "queries.json").write_text(
        json.dumps([{"id": e["id"], "query": e["query"]} for e in entries])
    )
    print(
        json.dumps(
            {
                "rows": len(rows),
                "dim": original.dim,
                "queries": len(entries),
                "original_rows": len(original.rows),
                "original_version": original.version,
            }
        )
    )


def run(args):
    started = time.perf_counter()
    rows = [Row(**item) for item in json.loads((args.bundle / "rows.json").read_text())]
    vectors = np.load(args.bundle / "vectors.npy")
    queries = json.loads((args.bundle / "queries.json").read_text())
    query_vectors = np.load(args.bundle / "queries.npy")
    fixture_read_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    backend = {"exact": Exact, "chroma": Chroma, "qdrant": Qdrant, "pgvector": Pgvector}[
        args.backend
    ](args.bundle, rows, vectors)
    build_ms = (time.perf_counter() - started) * 1000
    scope = Scope()
    oracle = ExactStore("oracle", vectors, rows)

    def expected(selected):
        return oracle.select_workspace(selected.workspace).select_evidence((selected.evidence(),))

    def exact(selected, vector):
        return expected(selected).search(
            vector,
            notebook=selected.notebook,
            system=selected.system,
            sourcebooks=selected.sources,
            content_only=selected.content_only,
            k=10,
        )

    def hybrid(selected, index, generation=0):
        return retrieve.hybrid_search(
            queries[index]["query"],
            k=10,
            depth=30,
            notebook=selected.notebook,
            system=selected.system,
            sourcebooks=None if selected.sources is None else list(selected.sources),
            content_only=selected.content_only,
            store=Bridge(backend, selected, generation),
        )

    # Shared raw query vectors; no encoder/model time is charged to any store.
    lookup = {
        retrieve._retrieval_text(q["query"], scope.system, "vector"): query_vectors[i : i + 1]
        for i, q in enumerate(queries)
    }

    def encode(texts):
        return np.concatenate([lookup[text] for text in texts])

    with patch("basilisk.index.load_encoder", return_value=(None, encode)):
        validations, overlaps, hybrid_overlaps = [], [], []
        for selected in scopes():
            expected_view = expected(selected)
            _, ids = expected_view.lexical_pool(
                notebook=selected.notebook,
                system=selected.system,
                sourcebooks=selected.sources,
                content_only=selected.content_only,
            )
            actual = backend.pool(selected)
            if [r.id for r in actual] != ids:
                raise AssertionError("scope lexical membership/order mismatch")
            result = backend.dense(selected, query_vectors[0], 10)
            if any(hit["id"] not in ids for hit in result):
                raise AssertionError("scope dense leak")
            if len(result) != min(10, len(ids)):
                raise AssertionError("scope dense count mismatch")
            validations.append({"scope": asdict(selected), "eligible": len(ids), "leaks": 0})
        for i, query in enumerate(queries):
            reference = exact(scope, query_vectors[i])
            dense = backend.dense(scope, query_vectors[i], 10)
            denominator = len(reference)
            overlap = len({h["id"] for h in reference} & {h["id"] for h in dense}) / denominator
            overlaps.append(overlap)
            baseline = retrieve.hybrid_search(
                query["query"],
                k=10,
                depth=30,
                notebook=scope.notebook,
                system=scope.system,
                content_only=True,
                store=expected(scope),
            )
            served = hybrid(scope, i)
            hybrid_overlaps.append(
                len({h["id"] for h in baseline} & {h["id"] for h in served}) / len(baseline)
            )
        measurements = {}
        for mode in ("dense", "hybrid"):
            for concurrency in (1, 4, 16):

                def operation(i, mode=mode):
                    start = time.perf_counter()
                    if mode == "dense":
                        backend.dense(scope, query_vectors[i % len(queries)], 10)
                    else:
                        hybrid(scope, i % len(queries))
                    return (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    times = list(executor.map(operation, range(args.repeats * len(queries))))
                elapsed = time.perf_counter() - start
                measurements[f"{mode}_c{concurrency}"] = latency(times) | {
                    "throughput_rps": len(times) / elapsed
                }
        retrieve._BM25_CACHE.clear()
        started = time.perf_counter()
        hybrid(scope, 0)
        cold_bm25_ms = (time.perf_counter() - started) * 1000
        beta_before = [row.id for row in backend.pool(replace(scope, workspace="beta"))]
        started = time.perf_counter()
        backend.delete()
        delete_ms = (time.perf_counter() - started) * 1000
        if backend.pool(scope) or backend.dense(scope, query_vectors[0], 10) or hybrid(scope, 0, 1):
            raise AssertionError("post-ack deleted source resurrected")
        if [row.id for row in backend.pool(replace(scope, workspace="beta"))] != beta_before:
            raise AssertionError("delete touched another workspace")
        started = time.perf_counter()
        backend.reopen()
        if (
            backend.pool(scope)
            or [r.id for r in backend.pool(replace(scope, workspace="beta"))] != beta_before
        ):
            raise AssertionError("reopen persistence mismatch")
        reopen_ms = (time.perf_counter() - started) * 1000
    report = {
        "backend": args.backend,
        "details": backend.details(),
        "fixture_read_ms": fixture_read_ms,
        "build_ms": build_ms,
        "rows": len(rows),
        "dim": int(vectors.shape[1]),
        "queries": len(queries),
        "fixture_vectors_sha256": hashlib.sha256(vectors.tobytes()).hexdigest(),
        "fixture_rows_sha256": hashlib.sha256((args.bundle / "rows.json").read_bytes()).hexdigest(),
        "query_vectors_sha256": hashlib.sha256(query_vectors.tobytes()).hexdigest(),
        "per_query_overlap": [{"id": query["id"], "dense": dense, "hybrid": hybrid}
            for query, dense, hybrid in zip(queries, overlaps, hybrid_overlaps, strict=True)],
        "validations": validations,
        "dense_overlap_at10_min": min(overlaps),
        "dense_overlap_at10_mean": statistics.mean(overlaps),
        "hybrid_overlap_at10_min": min(hybrid_overlaps),
        "hybrid_overlap_at10_mean": statistics.mean(hybrid_overlaps),
        "warm": measurements,
        "cold_bm25_first_query_ms": cold_bm25_ms,
        "delete_ack_ms": delete_ms,
        "post_ack_leaks": 0,
        "beta_retained": len(beta_before),
        "reopen_check_ms": reopen_ms,
        "client_rss_bytes_end": psutil.Process().memory_info().rss,
        "client_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "machine": {
            "system": platform.system(),
            "machine": platform.machine(),
            "physical_cpus": psutil.cpu_count(logical=False),
            "ram_bytes": psutil.virtual_memory().total,
        },
        "method": ("native client; loopback Docker servers; preencoded E5; "
                   "shared core BM25/RRF; exact only"),
        "limits": [
            "not a production adapter",
            "no ANN",
            "BM25 client-side, not native server sparse",
            "OS cache warm; reopen check is not a process cold start",
            "hosted cost zero; CPU unpriced",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "backend",
                    "build_ms",
                    "dense_overlap_at10_min",
                    "hybrid_overlap_at10_min",
                    "post_ack_leaks",
                    "delete_ack_ms",
                )
            }
        )
    )



def probe(args):
    """A fresh process opens the persisted store and checks post-delete scope."""
    started = time.perf_counter()
    if args.backend == "exact":
        backend = Exact.__new__(Exact)
        backend.path = args.bundle / "exact"
        backend.store = open_store(backend.path, backend.path / "meta.json")
    elif args.backend == "chroma":
        import chromadb
        from chromadb.config import Settings

        backend = Chroma.__new__(Chroma)
        backend.client = chromadb.PersistentClient(str(args.bundle / "chroma"),
            settings=Settings(anonymized_telemetry=False))
        backend.collection = backend.client.get_collection(COLLECTION, embedding_function=None)
    elif args.backend == "qdrant":
        import httpx

        url = os.environ["BASILISK_BENCH_QDRANT"]
        if urlparse(url).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("benchmark endpoint must be loopback")
        backend = Qdrant.__new__(Qdrant)
        backend.client = httpx.Client(base_url=url, timeout=60, trust_env=False)
    else:

        backend = Pgvector.__new__(Pgvector)
        backend._idle = queue.LifoQueue(maxsize=16)
        backend.slots = threading.BoundedSemaphore(16)
        backend.dsn = local_dsn()
    scope = Scope(workspace="beta")
    vector = np.load(args.bundle / "queries.npy")[0]
    backend.dense(scope, vector, 10)
    first_query_ms = (time.perf_counter() - started) * 1000
    client_rss = psutil.Process().memory_info().rss
    print(json.dumps({"phase": "first_dense", "backend": args.backend,
                      "internal_ms": first_query_ms}), flush=True)
    validation_started = time.perf_counter()
    rows = [Row(**item) for item in json.loads((args.bundle / "rows.json").read_text())]
    vectors = np.load(args.bundle / "vectors.npy")
    keep = [i for i, row in enumerate(rows) if not (
        row.metadata.get("workspace") == "alpha" and row.metadata.get("sourcebook") == "srd51")]
    oracle = ExactStore("post-delete", vectors[keep], [rows[i] for i in keep])
    checks = verify_persistence(backend, oracle, vector)
    report = {"backend": args.backend, "process_open_first_dense_ms": first_query_ms,
        "alpha_post_delete": 0, "beta_retained": checks["beta_retained"],
        "scope_checks": checks["scope_checks"], "client_rss_before_oracle_bytes": client_rss,
        "oracle_validation_ms": (time.perf_counter() - validation_started) * 1000}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def verify_persistence(backend, oracle, vector):
    """Check complete pools and dense top10 membership across scoped slices."""
    selected_scopes = scopes() + [replace(s, workspace="beta")
                                  for s in scopes() if s.workspace == "alpha"]
    for scope in selected_scopes:
        view = oracle.select_workspace(scope.workspace).select_evidence((scope.evidence(),))
        kwargs = dict(notebook=scope.notebook, system=scope.system,
                      sourcebooks=scope.sources, content_only=scope.content_only)
        _, ids = view.lexical_pool(**kwargs)
        by_id = {row.id: row for row in view.rows}
        expected = [by_id[chunk_id] for chunk_id in ids]
        if backend.pool(scope) != expected:
            raise AssertionError("fresh process pool provenance/order mismatch")
        reference = view.search(vector, k=10, **kwargs)
        actual = backend.dense(scope, vector, 10)
        if {h["id"] for h in actual} != {h["id"] for h in reference}:
            raise AssertionError("fresh process dense top10 mismatch")
    return {"scope_checks": len(selected_scopes),
            "beta_retained": len(backend.pool(Scope(workspace="beta")))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--backend", choices=("exact", "chroma", "qdrant", "pgvector"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.bundle)
    else:
        if args.backend is None or args.output is None or args.repeats < 1:
            parser.error("run requires backend, output and positive repeats")
        if args.probe:
            probe(args)
        else:
            run(args)


if __name__ == "__main__":
    main()
