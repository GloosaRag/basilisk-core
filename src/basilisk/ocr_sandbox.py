"""Sandboxed OCR child and its parent client.

The child (``python -I -m basilisk.ocr_sandbox '<limits>'``) lowers its own
hard limits and cuts the network before importing the optional OCR stack,
then reads length-prefixed PNG frames from stdin and writes one JSON line
per frame. One child serves a whole document, so the model loads once.

``SandboxOcrEngine`` is the parent side of that protocol: it sends one
frame per page, enforces a per-page deadline and turns any child failure
into an ``OcrError`` subclass so ingest can degrade fail-safe.

The uk/ru/en recognizer is the PP-OCRv5 ``eslav`` mobile model, which the
wheel does not bundle. Offline use therefore requires
``BASILISK_OCR_MODEL_DIR`` to be pre-seeded with the three bundled ``.onnx``
files (v6 det, v6 rec, cls) plus ``eslav_PP-OCRv5_rec_mobile.onnx``
(7.9 MB, ModelScope). ``Global.model_root_dir`` redirects every section, so
the bundled files must be copied there too. Without that directory the
child cannot fall back to the bundled default: the recognizer is eslav,
its model is missing, and the child reports ``OCR_UNAVAILABLE`` because the
sandbox has no network and cannot write.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import resource
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from typing import IO, Any, BinaryIO

from basilisk.ocr import (
    OCR_ENGINE,
    OcrError,
    OcrLine,
    OcrTimeout,
    OcrUnavailable,
    ocr_engine_version,
)

log = logging.getLogger(__name__)

MB = 1024 * 1024
# 3000 keeps small print at ~quadratic detection cost; T03 benchmarks
# 2000 vs 3000 before this moves.
MAX_SIDE_LEN = 3000
_UNAVAILABLE = "OCR_UNAVAILABLE"
_ERROR = "OCR_ERROR"
_route_logged = False


class OcrSandboxError(OcrError):
    """The OCR child crashed or returned output outside the protocol."""


def limit_self(cpu_s: int, memory_bytes: int) -> None:
    """Lower the child's own hard limits; it cannot raise them later.

    Address-space limits are not enforced on every OS (macOS); CPU and the
    parent's wall-clock deadline still are.
    """
    for name, value in (
        ("RLIMIT_CPU", cpu_s),
        ("RLIMIT_AS", memory_bytes),
        ("RLIMIT_FSIZE", 0),
        ("RLIMIT_NOFILE", 64),
        ("RLIMIT_CORE", 0),
    ):
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(getattr(resource, name), (value, value))


def _no_network(*_args: Any, **_kwargs: Any) -> Any:
    raise OSError("network access is disabled in the OCR sandbox")


def cut_network() -> None:
    """No socket can be opened from here on."""
    socket.socket = _no_network  # type: ignore[assignment,misc]
    socket.create_connection = _no_network
    socket.getaddrinfo = _no_network


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    return data if len(data) == size else b""


def _read_frame() -> bytes | None:
    """One length-prefixed frame, or None on EOF/short input. Pure I/O."""
    head = _read_exact(sys.stdin.buffer, 4)
    if not head:
        return None
    (size,) = struct.unpack(">I", head)
    if size == 0:
        return None
    frame = _read_exact(sys.stdin.buffer, size)
    return frame or None


def _emit(result: dict[str, Any]) -> None:
    line = json.dumps(result, ensure_ascii=False).encode("utf-8") + b"\n"
    sys.stdout.buffer.write(line)
    sys.stdout.buffer.flush()


def _params_from(
    args: dict[str, Any],
    *,
    engine_type: Any,
    ocr_version: Any,
    model_type: Any,
    lang_type: Any,
) -> dict[str, Any]:
    """RapidOCR params from child limits + caller-supplied enum values. Pure.

    RapidOCR requires real Enum members for engine/version/model and silently
    rejects strings, so the enum import stays outside this function; tests
    pass sentinel values instead.
    """
    params: dict[str, Any] = {
        "Det.engine_type": engine_type,
        "Cls.engine_type": engine_type,
        "Rec.engine_type": engine_type,
        "Rec.ocr_version": ocr_version,
        "Rec.model_type": model_type,
        "Rec.lang_type": lang_type,
        "EngineConfig.onnxruntime.intra_op_num_threads": int(
            args.get("threads", 1)
        ),
        "Global.max_side_len": MAX_SIDE_LEN,
    }
    model_dir = args.get("model_dir")
    if model_dir:
        params["Global.model_root_dir"] = str(model_dir)
    return params


def _engine_params(args: dict[str, Any]) -> dict[str, Any]:
    """Import-free params with plain-string enums for tests/back-compat. Pure."""
    return _params_from(
        args,
        engine_type="onnxruntime",
        ocr_version="PP-OCRv5",
        model_type="mobile",
        lang_type="eslav",
    )


def _log_route(model_dir: object) -> None:
    """One line per process: where the eslav model is expected to come from."""
    global _route_logged
    if _route_logged:
        return
    _route_logged = True
    where = str(model_dir) if model_dir else "bundled defaults (no Cyrillic)"
    log.info(
        "OCR route: eslav PP-OCRv5 mobile for uk/ru/en; model_root_dir=%s",
        where,
    )


def _load_engine(args: dict[str, Any]) -> Any | None:
    """RapidOCR, or None when the package or its models are absent.

    Imported here, never at module import: a core install without the ``ocr``
    extra must not pay for onnx/opencv/numpy. The network is already cut and
    the file-size limit is zero, so a missing eslav model fails here instead
    of downloading or writing anything.
    """
    try:
        from rapidocr import (
            EngineType,
            LangRec,
            ModelType,
            OCRVersion,
            RapidOCR,
        )
    except Exception as exc:
        log.warning("OCR stack unavailable (%s)", type(exc).__name__)
        return None
    _log_route(args.get("model_dir"))
    try:
        return RapidOCR(
            params=_params_from(
                args,
                engine_type=EngineType.ONNXRUNTIME,
                ocr_version=OCRVersion.PPOCRV5,
                model_type=ModelType.MOBILE,
                lang_type=LangRec.ESLAV,
            )
        )
    except Exception as exc:
        log.warning("OCR engine failed to load (%s)", type(exc).__name__)
        return None


def _axis_aligned(box: Any) -> list[float]:
    """Axis-aligned bounds of the detector's 4-point line quad. Pure."""
    xs = [float(point[0]) for point in box]
    ys = [float(point[1]) for point in box]
    return [min(xs), min(ys), max(xs), max(ys)]


def _output_lines(out: Any) -> list[dict[str, Any]]:
    """RapidOCR result -> protocol lines. Pure (reads attributes only)."""
    boxes = getattr(out, "boxes", None)
    if boxes is None:
        return []
    txts = getattr(out, "txts", None)
    scores = getattr(out, "scores", None)
    if txts is None:
        txts = ()
    if scores is None:
        scores = ()
    return [
        {
            "text": str(text),
            "bbox_px": _axis_aligned(box),
            "score": None if score is None else float(score),
        }
        for box, text, score in zip(boxes, txts, scores, strict=False)
    ]


def _recognize(engine: Any, frame: bytes, page: int) -> dict[str, Any]:
    """One page -> one protocol reply. Never raises for engine errors."""
    try:
        out = engine(frame, use_cls=False)
        return {"page": page, "ok": True, "lines": _output_lines(out),
                "engine": OCR_ENGINE, "version": ocr_engine_version()}
    except Exception:
        return {"page": page, "ok": False, "code": _ERROR}


def _unavailable(page: int) -> dict[str, Any]:
    return {"page": page, "ok": False, "code": _UNAVAILABLE}


def main(argv: list[str]) -> int:
    data = json.loads(argv[1]) if len(argv) > 1 else {}
    if not isinstance(data, dict):
        return 2
    args: dict[str, Any] = data
    limit_self(int(args.pop("cpu_s", 300)),
               int(args.pop("memory_mb", 2048)) * MB)
    cut_network()
    engine = _load_engine(args)
    page = 0
    while True:
        frame = _read_frame()
        if frame is None:
            # An unavailable child still answers once: the parent's empty
            # stdin probe and a missing optional package are both visible.
            if engine is None and page == 0:
                _emit(_unavailable(page))
            return 0
        if engine is None:
            _emit(_unavailable(page))
            return 0
        _emit(_recognize(engine, frame, page))
        page += 1


def _pump(stream: BinaryIO, out: queue.Queue[bytes | None]) -> None:
    try:
        try:
            for line in iter(stream.readline, b""):
                out.put(line)
        except (OSError, ValueError):
            pass  # the parent closed the pipe while we were reading
    finally:
        out.put(None)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _to_line(item: object) -> OcrLine:
    if not isinstance(item, dict):
        raise ValueError("line is not an object")
    text = item.get("text")
    bbox = item.get("bbox_px")
    score = item.get("score")
    if not isinstance(text, str):
        raise ValueError("line text is not a string")
    if (not isinstance(bbox, list) or len(bbox) != 4
            or not all(_is_number(v) for v in bbox)):
        raise ValueError("line bbox_px is not four numbers")
    if score is not None and not _is_number(score):
        raise ValueError("line score is not a number or null")
    return OcrLine(
        text,
        (float(bbox[0]), float(bbox[1]),
         float(bbox[2]), float(bbox[3])),
        None if score is None else float(score),
    )


def _to_lines(lines: object) -> list[OcrLine]:
    if not isinstance(lines, list):
        raise ValueError("lines is not a list")
    return [_to_line(item) for item in lines]


class SandboxOcrEngine:
    """``OcrEngine`` over one child process per document."""

    def __init__(
        self,
        *,
        model_dir: str | None = None,
        threads: int = 1,
        page_timeout_s: float = 60.0,
        cpu_s: int = 300,
        memory_mb: int = 2048,
        command: Sequence[str] | None = None,
    ) -> None:
        if page_timeout_s <= 0:
            raise ValueError(f"page_timeout_s must be positive, got "
                             f"{page_timeout_s}")
        if cpu_s < 1 or memory_mb < 1 or threads < 1:
            raise ValueError("cpu_s, memory_mb and threads must be positive")
        self.model_dir = model_dir
        self.threads = threads
        self.page_timeout_s = page_timeout_s
        self.cpu_s = cpu_s
        self.memory_mb = memory_mb
        self._command = list(command) if command else [
            sys.executable, "-I", "-m", "basilisk.ocr_sandbox"]
        # (name, version) the child reported; None until a page succeeds.
        self.engine_info: tuple[str, str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._replies: queue.Queue[bytes | None] | None = None
        self._next_page = 0

    def _limits(self) -> dict[str, Any]:
        return {
            "cpu_s": self.cpu_s,
            "memory_mb": self.memory_mb,
            "threads": self.threads,
            "model_dir": self.model_dir,
        }

    def _start(self) -> None:
        try:
            proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                [*self._command, json.dumps(self._limits())],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                # Own session: a library that forks cannot keep the pipes
                # open and defeat the kill below.
                start_new_session=True,
            )
        except OSError:
            raise OcrSandboxError("OCR child failed to start") from None
        if proc.stdout is None:
            proc.kill()
            proc.wait()
            raise OcrSandboxError("OCR child has no output pipe")
        replies: queue.Queue[bytes | None] = queue.Queue()
        thread = threading.Thread(
            target=_pump, args=(proc.stdout, replies), daemon=True)
        thread.start()
        self._proc, self._replies = proc, replies
        # A fresh child counts pages from zero, so a restart must not
        # continue the old ordinal.
        self._next_page = 0

    def _ensure(self) -> tuple[
        subprocess.Popen[bytes], queue.Queue[bytes | None]
    ]:
        if self._proc is None or self._replies is None:
            self._start()
        if self._proc is None or self._replies is None:
            raise OcrSandboxError("OCR child failed to start")
        return self._proc, self._replies

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        self._replies = None
        if proc is None:
            return
        # Kill the whole group: a forked descendant holding the pipe would
        # otherwise block close() forever and defeat the page deadline.
        with contextlib.suppress(OSError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=5)
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()

    def _write_frame(self, stdin: IO[bytes], frame: bytes,
                     deadline: float) -> None:
        """Write one length-prefixed frame within the page deadline.

        A plain write blocks forever if the child stops reading (a full pipe
        buffer), so it runs on a writer thread that is abandoned at the
        deadline: the child is killed, the write then fails with EPIPE.
        """
        def write() -> None:
            try:
                stdin.write(struct.pack(">I", len(frame)))
                stdin.write(frame)
                stdin.flush()
            except (OSError, ValueError):
                pass  # the reply path reports the dead child

        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        writer.join(max(deadline - time.monotonic(), 0.0))
        if writer.is_alive():
            self._kill()
            raise OcrTimeout("OCR page write exceeded its deadline")

    def recognize(self, frame: bytes) -> list[OcrLine]:
        proc, replies = self._ensure()
        stdin = proc.stdin
        if stdin is None:
            self._kill()
            raise OcrSandboxError("OCR child has no input pipe")
        deadline = time.monotonic() + self.page_timeout_s
        self._write_frame(stdin, frame, deadline)
        return self._reply(replies, deadline, self._next_page)

    def _reply(
        self,
        replies: queue.Queue[bytes | None],
        deadline: float,
        expected: int,
    ) -> list[OcrLine]:
        remaining = max(deadline - time.monotonic(), 0.0)
        try:
            raw = replies.get(timeout=remaining)
        except queue.Empty:
            self._kill()
            raise OcrTimeout("OCR page exceeded its deadline") from None
        if raw is None:
            self._kill()
            raise OcrSandboxError("OCR child stopped") from None
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._kill()
            raise OcrSandboxError(
                "OCR child sent invalid output") from None
        if not isinstance(data, dict):
            self._kill()
            raise OcrSandboxError(
                "OCR child sent invalid output") from None
        # A restarted child would count from zero again; accepting its reply
        # would attach another page's text to this page.
        if data.get("page") != expected:
            self._kill()
            raise OcrSandboxError("OCR child replied out of order")
        if data.get("ok") is True:
            try:
                lines = _to_lines(data.get("lines"))
            except (TypeError, ValueError):
                self._kill()
                raise OcrSandboxError(
                    "OCR child sent invalid lines") from None
            engine, version = data.get("engine"), data.get("version")
            if (isinstance(engine, str) and engine
                    and isinstance(version, str) and version):
                self.engine_info = (engine, version)
            self._next_page = expected + 1
            return lines
        if data.get("code") == _UNAVAILABLE:
            self._kill()
            raise OcrUnavailable(
                "OCR engine or its models are not installed")
        self._kill()
        raise OcrSandboxError("OCR child reported a failure")

    def close(self) -> None:
        """Kill and reap the child; safe to call more than once."""
        self._kill()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
