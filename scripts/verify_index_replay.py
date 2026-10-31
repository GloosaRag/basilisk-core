"""Real E5 replay on an isolated copy; two core API hosts + worker, no HTTP."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path
from uuid import uuid4


def require(condition):
    if not condition:
        raise RuntimeError("index replay qualification failed")


def serve(directory, role, pipe, query, expected_sources):
    from basilisk import index, retrieve, settings, store
    from basilisk.api import ExecutionContext, Ports, RagEngine, SearchRequest
    from basilisk.settings import Settings
    from basilisk.snapshots import activate_checkpoint, checkpoint, stage_replay

    root = Path(directory)
    with (root / f"{role}.log").open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        config = Settings(data_dir=root, hf_offline=True, torch_threads=2)
        settings.configure(config)
        engine = RagEngine(ports=Ports(query_lang_detect_fn=lambda query: None))
        pinned = None
        pipe.send({"ready": role})
        try:
            while True:
                request = pipe.recv()
                op = request["op"]
                if op == "stop":
                    break
                if op in ("observe", "pin", "pinned"):
                    if op == "pin":
                        pinned = retrieve.open_index()
                    st = pinned if op == "pinned" else retrieve.open_index()
                    if st is None:
                        raise RuntimeError("no pinned build")
                    if op != "pinned":
                        result = engine.search(
                            SearchRequest(query=query, use_intent=False, k=5),
                            context=ExecutionContext.local(),
                        )
                        require(result.hits)
                        if expected_sources:
                            require({h.source for h in result.hits} <= set(expected_sources))
                    ids = [row.id for row in st.rows]
                    signature = hashlib.sha256(
                        json.dumps(
                            [[row.id, row.text, row.metadata] for row in st.rows], sort_keys=True
                        ).encode()
                    ).hexdigest()
                    pipe.send(
                        {
                            "role": role,
                            "version": st.version,
                            "rows": len(ids),
                            "signature": signature,
                        }
                    )
                elif op == "stage":
                    target = stage_replay(request["build"], expected_build=request["expected"])
                    pipe.send({"target": target})
                elif op == "activate":
                    result = activate_checkpoint(
                        request["build"], expected_build=request["expected"]
                    )
                    pipe.send({"active": result})
                elif op == "checkpoint":
                    pipe.send({"checkpoint": checkpoint(expected_build=request["expected"])})
                elif op == "hold":
                    with index._write_lock(config.index_dir):
                        pipe.send({"locked": True})
                        pipe.recv()
                    pipe.send({"released": True})
                elif op in ("crash-before", "crash-after"):
                    original = store.os.replace

                    def replace(src, dst, op=op, original=original):
                        if Path(dst) == config.meta_path:
                            if op == "crash-after":
                                original(src, dst)
                            pipe.send({"phase": op})
                            pipe.recv()
                            if op == "crash-before":
                                original(src, dst)
                        else:
                            original(src, dst)

                    store.os.replace = replace
                    activate_checkpoint(request["build"], expected_build=request["expected"])
                else:
                    raise RuntimeError("unknown command")
        except BaseException as exc:
            pipe.send({"error_type": type(exc).__name__, "error": str(exc)})
            raise


def main():
    from basilisk import settings, store
    from basilisk.settings import Settings
    from basilisk.snapshots import _build, checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--expected-source", action="append", default=[])
    parser.add_argument("--expected-rows", type=int)
    args = parser.parse_args()
    original = Settings(data_dir=args.source_data)
    if args.output_root.resolve().is_relative_to(original.data_dir):
        parser.error("output must be outside the read-only source data directory")
    source = store.read_manifest(original.meta_path)
    root = args.output_root.resolve() / str(uuid4())
    config = Settings(data_dir=root, hf_offline=True, torch_threads=2)
    build = _build(source.get("build"))
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(mode=0o700)
    dest = store.build_dir(config.index_dir, build)
    dest.mkdir(parents=True, mode=0o700)
    for name in (store.VECTORS_FILE, store.CHUNKS_FILE):
        shutil.copyfile(store.build_dir(original.index_dir, build) / name, dest / name)
        (dest / name).chmod(0o600)
    config.meta_path.write_text(json.dumps(source))
    config.meta_path.chmod(0o600)
    for name in ("source-access.json", ".sealed"):
        if (original.index_dir / name).exists():
            shutil.copyfile(original.index_dir / name, config.index_dir / name)
            (config.index_dir / name).chmod(0o600)
    for source_path, target_path in (
        (
            original.index_dir / "manifests" / (build + ".json"),
            config.index_dir / "manifests" / (build + ".json"),
        ),
        (store.build_dir(original.index_dir, build) / "manifest.json", dest / "manifest.json"),
    ):
        if source_path.exists():
            target_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(source_path, target_path)
            target_path.chmod(0o600)
    settings.configure(config)
    store.clear_cache()
    checkpoint(expected_build=build)
    context = mp.get_context("spawn")
    processes = []

    def launch(role):
        parent, child = context.Pipe()
        process = context.Process(
            target=serve, args=(str(root), role, child, args.query, args.expected_source)
        )
        process.start()
        processes.append(process)
        require(parent.poll(60))
        require("ready" in parent.recv())
        return process, parent

    def recv(pipe, timeout=180):
        if not pipe.poll(timeout):
            raise RuntimeError("child operation timeout")
        value = pipe.recv()
        if "error" in value:
            raise RuntimeError(json.dumps(value))
        return value

    def call(pipe, op, **kw):
        pipe.send({"op": op, **kw})
        return recv(pipe)

    try:
        _p1, a = launch("api1")
        _p2, b = launch("api2")
        pw, w = launch("worker")
        initial = [call(pipe, "pin") for pipe in (a, b, w)]
        require(len({r["signature"] for r in initial}) == 1)
        require(len({r["rows"] for r in initial}) == 1)
        if args.expected_rows is not None:
            require(initial[0]["rows"] == args.expected_rows)
        print("Three core consumers agree:", initial[0]["rows"], "rows", flush=True)
        started = time.perf_counter()
        w.send({"op": "stage", "build": build, "expected": build})
        during = [call(pipe, "observe") for pipe in (a, b)]
        require({r["version"] for r in during} == {build})
        target = recv(w)["target"]
        replay_ms = (time.perf_counter() - started) * 1000
        require(store.read_manifest(config.meta_path)["build"] == build)
        print("Actual E5 chunk replay staged; active pointer unchanged", flush=True)
        w.send({"op": "crash-before", "build": target, "expected": build})
        require(recv(w)["phase"] == "crash-before")
        pw.kill()
        pw.join(10)
        require(all(call(pipe, "observe")["version"] == build for pipe in (a, b)))
        pw, w = launch("worker-after")
        w.send({"op": "crash-after", "build": target, "expected": build})
        require(recv(w)["phase"] == "crash-after")
        pw.kill()
        pw.join(10)
        after = [call(pipe, "observe") for pipe in (a, b)]
        require({r["version"] for r in after} == {target})
        pw, w = launch("worker-final")
        after.append(call(w, "observe"))
        require(len({r["signature"] for r in after + initial}) == 1)
        require(all(call(pipe, "pinned")["version"] == build for pipe in (a, b)))
        print("SIGKILL before/after pointer: complete old/new; pinned readers stable", flush=True)
        call(w, "activate", build=build, expected=target)
        require({call(pipe, "observe")["version"] for pipe in (a, b, w)} == {build})
        call(w, "activate", build=target, expected=build)
        require({call(pipe, "observe")["version"] for pipe in (a, b, w)} == {target})
        w.send({"op": "hold"})
        require(recv(w)["locked"])
        _pc, c = launch("contending-writer")
        c.send({"op": "checkpoint", "expected": target})
        require(not c.poll(0.3))
        require(call(a, "observe")["version"] == target)
        w.send({"release": True})
        require(recv(w)["released"])
        require(recv(c)["checkpoint"] == target)
        c.send({"op": "stop"})
        report = {
            "data_dir": str(root),
            "rows": initial[0]["rows"],
            "real_encoder": "cached E5",
            "original_build": build,
            "replayed_build": target,
            "replay_ms": replay_ms,
            "three_core_processes_agree": True,
            "same_source_ids_and_full_corpus_hash": True,
            "sigkill_before_pointer_keeps_old": True,
            "sigkill_after_pointer_complete_new": True,
            "pinned_readers_unchanged": True,
            "rollback_and_forward_verified": True,
            "single_writer_flock_serializes_processes": True,
            "readers_serve_while_writer_holds_lock": True,
            "http_or_deployed_backend_claim": False,
            "hosted_calls": 0,
        }
        (root / "verification.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        for pipe in (a, b, w):
            pipe.send({"op": "stop"})
    finally:
        for process in processes:
            process.join(3)
            if process.is_alive():
                process.kill()
                process.join(5)


if __name__ == "__main__":
    main()
