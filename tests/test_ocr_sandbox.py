"""Tests for the sandboxed OCR child and parent client.

No rapidocr install or model download is involved: the parent protocol is
exercised through tiny stub children, while the real module is spawned only
for its absent-engine path and import boundary.
"""

import json
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import ocr, ocr_sandbox

HEAVY = ("rapidocr", "onnxruntime", "cv2", "numpy")

PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
import basilisk.ocr_sandbox
print(",".join(m for m in sys.argv[2].split(",") if m in sys.modules) or "-")
"""

CUT_NETWORK_PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
from basilisk import ocr_sandbox
ocr_sandbox.cut_network()
for call in (
    lambda: __import__("socket").socket(),
    lambda: __import__("socket").create_connection(("example.com", 80)),
    lambda: __import__("socket").getaddrinfo("example.com", 80),
):
    try:
        call()
    except OSError:
        print("blocked")
    else:
        print("open")
"""

STUB = r"""
import json, struct, sys
page = 0
while True:
    head = sys.stdin.buffer.read(4)
    if len(head) < 4:
        break
    size = struct.unpack(">I", head)[0]
    if size == 0:
        break
    data = sys.stdin.buffer.read(size)
    out = {"page": page, "ok": True, "engine": "rapidocr",
           "version": "9.9.9", "lines": [
        {"text": str(len(data)), "bbox_px": [1, 2, 3, 4], "score": 0.75},
        {"text": "no-score", "bbox_px": [5, 6, 7, 8], "score": None},
    ]}
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
    page += 1
"""

SLOW = r"""
import struct, sys, time
head = sys.stdin.buffer.read(4)
if len(head) == 4:
    sys.stdin.buffer.read(struct.unpack(">I", head)[0])
time.sleep(30)
"""

STUCK = r"""
import sys, time
sys.stdin.buffer.read(4)  # header only: the body write must block
time.sleep(30)
"""

BAD_JSON = r"""
import sys
sys.stdin.buffer.read(4)
sys.stdout.write("not json\n")
sys.stdout.flush()
"""

BAD_LINES = r"""
import sys
sys.stdin.buffer.read(4)
sys.stdout.write('{"page": 0, "ok": true, "lines": [{"text": 3}]}\n')
sys.stdout.flush()
"""

EXITS = "import sys\nsys.exit(3)\n"

UNAVAILABLE = r"""
import sys
sys.stdin.buffer.read(4)
sys.stdout.write('{"page": 0, "ok": false, "code": "OCR_UNAVAILABLE"}\n')
sys.stdout.flush()
"""

FAILED = r"""
import sys
sys.stdin.buffer.read(4)
sys.stdout.write('{"page": 0, "ok": false, "code": "OCR_ERROR"}\n')
sys.stdout.flush()
"""

WRONG_PAGE = r"""
import sys
sys.stdin.buffer.read(4)
sys.stdout.write('{"page": 1, "ok": true, "lines": []}\n')
sys.stdout.flush()
"""


def _command(script):
    return [sys.executable, "-u", "-c", script]


class _CapturingEngine(ocr_sandbox.SandboxOcrEngine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.started = None

    def _start(self):
        super()._start()
        self.started = self._proc


class _Result:
    boxes = [((1, 2), (3, 2), (3, 4), (1, 4))]
    txts = ("hello",)
    scores = (0.8,)


class _FakeEngine:
    def __call__(self, frame, use_cls=False):
        return _Result()


class _BoomEngine:
    def __call__(self, frame, use_cls=False):
        raise RuntimeError("boom")


class _RecordingEngine:
    def __init__(self, params):
        self.params = params


class LimitsTest(unittest.TestCase):
    def test_limit_self_sets_every_hard_limit(self):
        names = {
            getattr(ocr_sandbox.resource, name): name
            for name in ("RLIMIT_CPU", "RLIMIT_AS", "RLIMIT_FSIZE",
                         "RLIMIT_NOFILE", "RLIMIT_CORE")
        }
        with patch.object(ocr_sandbox.resource, "setrlimit") as set_limit:
            ocr_sandbox.limit_self(7, 1234)
        actual = {
            names[call.args[0]]: call.args[1]
            for call in set_limit.call_args_list
        }
        self.assertEqual(actual, {
            "RLIMIT_CPU": (7, 7),
            "RLIMIT_AS": (1234, 1234),
            "RLIMIT_FSIZE": (0, 0),
            "RLIMIT_NOFILE": (64, 64),
            "RLIMIT_CORE": (0, 0),
        })

    def test_limit_self_ignores_an_os_that_refuses_a_limit(self):
        with patch.object(ocr_sandbox.resource, "setrlimit",
                          side_effect=OSError):
            ocr_sandbox.limit_self(1, 1)

    def test_cut_network_blocks_sockets_in_a_fresh_process(self):
        out = subprocess.run(
            [sys.executable, "-c", CUT_NETWORK_PROBE, str(SRC)],
            capture_output=True, text=True, timeout=120, check=True)
        self.assertEqual(out.stdout.split(), ["blocked"] * 3)


class EngineParamsTest(unittest.TestCase):
    def test_pure_builder_sets_eslav_v5_mobile(self):
        params = ocr_sandbox._params_from(
            {"threads": 2},
            engine_type="ENGINE",
            ocr_version="VERSION",
            model_type="MODEL",
            lang_type="LANG",
        )
        self.assertEqual(params["Det.engine_type"], "ENGINE")
        self.assertEqual(params["Cls.engine_type"], "ENGINE")
        self.assertEqual(params["Rec.engine_type"], "ENGINE")
        self.assertEqual(params["Rec.ocr_version"], "VERSION")
        self.assertEqual(params["Rec.model_type"], "MODEL")
        self.assertEqual(params["Rec.lang_type"], "LANG")
        self.assertEqual(
            params["EngineConfig.onnxruntime.intra_op_num_threads"], 2)
        self.assertEqual(params["Global.max_side_len"], 3000)
        self.assertNotIn("Global.model_root_dir", params)

    def test_import_free_params_use_string_defaults(self):
        params = ocr_sandbox._engine_params({"model_dir": "/models"})
        self.assertEqual(params["Rec.lang_type"], "eslav")
        self.assertEqual(params["Rec.ocr_version"], "PP-OCRv5")
        self.assertEqual(params["Global.model_root_dir"], "/models")

    def test_load_engine_passes_enum_members_and_model_root(self):
        module = types.ModuleType("rapidocr")
        module.EngineType = types.SimpleNamespace(ONNXRUNTIME="engine")
        module.OCRVersion = types.SimpleNamespace(PPOCRV5="version")
        module.ModelType = types.SimpleNamespace(MOBILE="model")
        module.LangRec = types.SimpleNamespace(ESLAV="lang")
        module.RapidOCR = _RecordingEngine
        with patch.dict(sys.modules, {"rapidocr": module}):
            engine = ocr_sandbox._load_engine(
                {"threads": 2, "model_dir": "/models"})
        self.assertIsInstance(engine, _RecordingEngine)
        self.assertEqual(engine.params["Rec.engine_type"], "engine")
        self.assertEqual(engine.params["Rec.ocr_version"], "version")
        self.assertEqual(engine.params["Rec.model_type"], "model")
        self.assertEqual(engine.params["Rec.lang_type"], "lang")
        self.assertEqual(engine.params["Global.model_root_dir"], "/models")


class ProtocolTest(unittest.TestCase):
    def test_length_prefixed_frames_round_trip(self):
        engine = ocr_sandbox.SandboxOcrEngine(command=_command(STUB))
        try:
            lines = engine.recognize(b"abcd")
            self.assertEqual([line.text for line in lines],
                             ["4", "no-score"])
            self.assertEqual(lines[0].bbox, (1.0, 2.0, 3.0, 4.0))
            self.assertAlmostEqual(lines[0].confidence, 0.75)
            self.assertIsNone(lines[1].confidence)
            self.assertEqual(engine.engine_info, ("rapidocr", "9.9.9"))
            # The second frame reuses the same child and gets a new ordinal.
            self.assertEqual(engine.recognize(b"xy")[0].text, "2")
        finally:
            engine.close()

    def test_model_dir_reaches_the_child_limits(self):
        engine = _CapturingEngine(
            model_dir="/models", command=_command(STUB))
        try:
            engine.recognize(b"x")
        finally:
            engine.close()
        limits = json.loads(engine.started.args[-1])
        self.assertEqual(limits["model_dir"], "/models")

    def test_output_lines_maps_quads_and_drops_missing_boxes(self):
        self.assertEqual(ocr_sandbox._output_lines(_Result()), [{
            "text": "hello",
            "bbox_px": [1.0, 2.0, 3.0, 4.0],
            "score": 0.8,
        }])
        self.assertEqual(
            ocr_sandbox._output_lines(type("E", (), {"boxes": None})()), [])

    def test_recognize_echoes_the_frame_ordinal(self):
        reply = ocr_sandbox._recognize(_FakeEngine(), b"x", 4)
        self.assertEqual(reply["page"], 4)
        self.assertTrue(reply["ok"])
        # The child names its engine and its installed version.
        self.assertEqual(reply["engine"], "rapidocr")
        self.assertEqual(reply["version"], ocr.ocr_engine_version())

    def test_recognize_turns_an_engine_error_into_a_code(self):
        self.assertEqual(
            ocr_sandbox._recognize(_BoomEngine(), b"x", 2),
            {"page": 2, "ok": False, "code": "OCR_ERROR"})

    def test_unavailable_reply_raises_ocr_unavailable(self):
        with self.assertRaises(ocr.OcrUnavailable) as caught:
            self._recognize_with(UNAVAILABLE)
        self.assertNotIn("Traceback", str(caught.exception))

    def test_failed_reply_raises_a_sandbox_error(self):
        with self.assertRaises(ocr_sandbox.OcrSandboxError):
            self._recognize_with(FAILED)

    def test_wrong_page_ordinal_raises_a_sandbox_error(self):
        with self.assertRaises(ocr_sandbox.OcrSandboxError):
            self._recognize_with(WRONG_PAGE)

    def _recognize_with(self, script):
        engine = ocr_sandbox.SandboxOcrEngine(command=_command(script))
        try:
            return engine.recognize(b"x")
        finally:
            engine.close()


class DeadlineTest(unittest.TestCase):
    def test_a_child_that_stops_reading_times_out_on_write(self):
        engine = _CapturingEngine(
            command=_command(STUCK), page_timeout_s=0.2)
        try:
            with self.assertRaises(ocr.OcrTimeout):
                engine.recognize(b"x" * (1 << 20))  # larger than the pipe
            self.assertIsNotNone(engine.started)
            self.assertIsNotNone(engine.started.poll())
        finally:
            engine.close()

    def test_a_slow_page_is_killed_and_reaped(self):
        engine = _CapturingEngine(
            command=_command(SLOW), page_timeout_s=0.2)
        try:
            started = time.monotonic()
            with self.assertRaises(ocr.OcrTimeout) as caught:
                engine.recognize(b"x")
            self.assertLess(time.monotonic() - started, 5)
            self.assertNotIn("Traceback", str(caught.exception))
            self.assertIsNotNone(engine.started)
            self.assertIsNotNone(engine.started.poll())
        finally:
            engine.close()


class CloseTest(unittest.TestCase):
    def test_close_is_idempotent(self):
        engine = ocr_sandbox.SandboxOcrEngine(command=_command(STUB))
        try:
            engine.recognize(b"x")
        finally:
            engine.close()
        engine.close()  # must not raise or kill anything else


class MalformedOutputTest(unittest.TestCase):
    def _assert_sandbox_error(self, script):
        engine = ocr_sandbox.SandboxOcrEngine(command=_command(script))
        try:
            with self.assertRaises(ocr_sandbox.OcrSandboxError) as caught:
                engine.recognize(b"x")
        finally:
            engine.close()
        self.assertNotIn("Traceback", str(caught.exception))

    def test_non_json_output(self):
        self._assert_sandbox_error(BAD_JSON)

    def test_json_with_invalid_lines(self):
        self._assert_sandbox_error(BAD_LINES)

    def test_child_that_exits_without_a_reply(self):
        self._assert_sandbox_error(EXITS)


class RealChildTest(unittest.TestCase):
    @unittest.skipIf(ocr.ocr_available(), "rapidocr extra is installed")
    def test_missing_engine_replies_once_and_exits_zero(self):
        payloads = (b"", struct.pack(">I", 3) + b"png")
        for payload in payloads:
            with self.subTest(payload=payload):
                proc = subprocess.run(
                    [sys.executable, "-I", "-m", "basilisk.ocr_sandbox",
                     "{}"],
                    input=payload, capture_output=True, timeout=120)
                self.assertEqual(
                    proc.returncode, 0,
                    proc.stderr.decode("utf-8", errors="replace"))
                replies = [json.loads(line)
                           for line in proc.stdout.splitlines()]
                self.assertEqual(replies, [{
                    "page": 0, "ok": False, "code": "OCR_UNAVAILABLE"}])

    @unittest.skipIf(ocr.ocr_available(), "rapidocr extra is installed")
    def test_missing_models_never_download_or_write(self):
        with tempfile.TemporaryDirectory() as model_dir:
            engine = ocr_sandbox.SandboxOcrEngine(model_dir=model_dir)
            try:
                with self.assertRaises(ocr.OcrUnavailable):
                    engine.recognize(b"png")
            finally:
                engine.close()
            self.assertEqual(list(Path(model_dir).iterdir()), [])


class ImportBoundaryTest(unittest.TestCase):
    def test_import_loads_no_ocr_stack(self):
        out = subprocess.run(
            [sys.executable, "-c", PROBE, str(SRC), ",".join(HEAVY)],
            capture_output=True, text=True, timeout=120, check=True)
        self.assertEqual(out.stdout.strip(), "-")


if __name__ == "__main__":
    unittest.main()
