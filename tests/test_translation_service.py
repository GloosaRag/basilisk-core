"""Translation service (TZ C7.3, audit CORE-41/42).

Result LRU, negative load cache with TTL, per-request time budget,
truncation warning, beams/int8/threads from Settings, and a status
snapshot. Fake tokenizer and model: no weights, no network.
"""

import unittest
from pathlib import Path
from unittest import mock

from basilisk import retrieve, settings, translate
from basilisk.settings import Settings

QUERY = "Які підкласи є у жерця"


class FakeTokenizer:
    def __init__(self, n_tokens=6):
        self.n = n_tokens

    def __call__(self, text, **kw):
        return {"input_ids": list(range(self.n))}

    def decode(self, ids, skip_special_tokens=True):
        return "Какие подклассы у жреца"


class FakeModel:
    def __init__(self):
        self.calls = []

    def generate(self, **kw):
        self.calls.append({k: v for k, v in kw.items() if k != "input_ids"})
        return [[1, 2, 3]]


class ServiceTest(unittest.TestCase):
    def setUp(self):
        translate.reset()
        self.addCleanup(translate.reset)
        self.model = FakeModel()
        self.tok = FakeTokenizer()

    def use(self, **kw):
        s = Settings(data_dir=Path("/tmp/basilisk-test-data"), **kw)
        ctx = settings.override(s)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def loaded(self):
        return mock.patch.object(translate, "_load_marianmt",
                                 return_value=(self.tok, self.model))

    def test_same_question_translates_once(self):
        with self.loaded():
            a = translate.translate_result(QUERY, "uk", "ru")
            b = translate.translate_result(QUERY, "uk", "ru")
        self.assertEqual(a, b)
        self.assertEqual(len(self.model.calls), 1)
        status = translate.service_status()
        self.assertEqual((status.cache_hits, status.cache_misses), (1, 1))
        self.assertEqual(status.cached_results, 1)

    def test_failures_are_not_cached(self):
        self.tok.decode = lambda ids, skip_special_tokens=True: ""
        with self.loaded():
            translate.translate_result(QUERY, "uk", "ru")
            r = translate.translate_result(QUERY, "uk", "ru")
        self.assertEqual(r.status, "failed")
        self.assertEqual(len(self.model.calls), 2)

    def test_greedy_by_default_and_beams_from_settings(self):
        self.use()
        with self.loaded():
            translate.translate_result(QUERY, "uk", "ru")
        self.assertEqual(self.model.calls[-1],
                         {"max_length": 2 * 6 + 16, "num_beams": 1})
        self.use(translate_beams=None)
        with self.loaded():
            translate.translate_result(QUERY, "uk", "ru")
        self.assertNotIn("num_beams", self.model.calls[-1])  # model's own

    def test_long_query_is_cut_and_warned_without_its_text(self):
        self.tok.n = 200
        with self.loaded(), self.assertLogs(translate.log, "WARNING") as logs:
            r = translate.translate_result(QUERY, "uk", "ru")
        self.assertTrue(r.translated)
        self.assertTrue(r.truncated)
        self.assertIn("200 tokens", logs.output[0])
        self.assertNotIn(QUERY, "".join(logs.output))
        self.assertEqual(self.model.calls[-1]["max_length"],
                         2 * translate.MAX_INPUT_TOKENS + 16)

    def test_short_query_is_not_marked_truncated(self):
        with self.loaded():
            self.assertFalse(translate.translate_result(QUERY, "uk", "ru").truncated)


class NegativeCacheTest(unittest.TestCase):
    def setUp(self):
        translate.reset()
        self.addCleanup(translate.reset)
        self.loads = 0

    def failing_snapshot(self):
        def snapshot(model_id, local_files_only):
            self.loads += 1
            raise OSError("broken")
        return mock.patch.object(translate, "_local_snapshot",
                                 side_effect=lambda m: snapshot(m, True))

    def test_slow_failure_is_not_retried_until_the_ttl(self):
        with self.failing_snapshot(), \
                mock.patch.object(translate, "SLOW_FAILURE_S", 0.0):
            self.assertIsNone(translate._load_marianmt("uk", "ru"))
            self.assertIsNone(translate._load_marianmt("uk", "ru"))
        self.assertEqual(self.loads, 1)
        self.assertIn("uk->ru", translate.service_status().retry_in)

    def test_after_the_ttl_the_load_is_retried(self):
        with self.failing_snapshot(), \
                mock.patch.object(translate, "SLOW_FAILURE_S", 0.0), \
                mock.patch.object(translate, "LOAD_RETRY_S", 0.0):
            translate._load_marianmt("uk", "ru")
            translate._load_marianmt("uk", "ru")
            self.assertEqual(translate.service_status().retry_in, {})
        self.assertEqual(self.loads, 2)

    def test_fast_failure_is_retried_at_once(self):
        with self.failing_snapshot():
            translate._load_marianmt("uk", "ru")
            translate._load_marianmt("uk", "ru")
        self.assertEqual(self.loads, 2)

    def test_status_lists_loaded_pairs_only(self):
        translate._marianmt_cache.get_or_create(("uk", "en"), lambda: ("t", "m"))
        translate._marianmt_cache.get_or_create(("uk", "xx"), lambda: None)
        self.assertEqual(translate.service_status().loaded, ("uk->en",))


class BudgetTest(unittest.TestCase):
    class Recorder:
        def __init__(self):
            self.targets = []

        def translate(self, text, src, tgt):
            self.targets.append(tgt)
            return f"{text} [{tgt}]"

    def test_spent_budget_leaves_the_rest_raw(self):
        ticks = iter([0.0, 0.0, 0.5, 2.5])  # start, en, ru, de (seconds)
        tr = self.Recorder()
        with self.assertLogs(retrieve.log, "WARNING") as logs:
            out = retrieve.query_variants(QUERY, "uk", ["en", "ru", "de"], tr,
                                          budget_ms=2000, clock=lambda: next(ticks))
        self.assertEqual(out, [f"{QUERY} [en]", f"{QUERY} [ru]", QUERY])
        self.assertEqual(tr.targets, ["en", "ru"])
        self.assertIn("de", logs.output[0])

    def test_zero_budget_means_no_limit(self):
        tr = self.Recorder()
        out = retrieve.query_variants(QUERY, "uk", ["en", "ru"], tr,
                                      budget_ms=0, clock=lambda: 1e9)
        self.assertEqual(tr.targets, ["en", "ru"])
        self.assertEqual(len(out), 2)


class TorchKnobsTest(unittest.TestCase):
    def test_quantize_leaves_non_torch_models_alone(self):
        model = object()
        self.assertIs(translate._quantize(model, "uk->ru"), model)

    def test_quantize_falls_back_to_fp32(self):
        import torch

        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        with mock.patch.object(torch.ao.quantization, "quantize_dynamic",
                               side_effect=RuntimeError("no engine")), \
                self.assertLogs(translate.log, "WARNING"):
            self.assertIs(translate._quantize(model, "uk->ru"), model)

    def test_quantize_swaps_linear_layers(self):
        import torch

        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        out = translate._quantize(model, "uk->ru")
        self.assertIsNot(out, model)
        self.assertNotIsInstance(out[0], torch.nn.Linear)

    def test_threads_are_set_once(self):
        import torch

        self.addCleanup(setattr, translate, "_threads_set", None)
        translate._threads_set = None
        with mock.patch.object(torch, "set_num_threads") as set_threads:
            translate._apply_threads(3)
            translate._apply_threads(3)
            translate._apply_threads(None)
        set_threads.assert_called_once_with(3)


class SettingsTest(unittest.TestCase):
    def test_defaults(self):
        s = Settings.from_env({}, cwd=Path("/tmp"))
        self.assertEqual((s.translate_beams, s.translate_int8,
                          s.translate_budget_ms, s.torch_threads),
                         (1, False, 2000, None))

    def test_env_values(self):
        s = Settings.from_env({"BASILISK_TRANSLATE_BEAMS": "0",
                               "BASILISK_TRANSLATE_INT8": "1",
                               "BASILISK_TRANSLATE_BUDGET_MS": "0",
                               "BASILISK_TORCH_THREADS": "6"}, cwd=Path("/tmp"))
        self.assertEqual((s.translate_beams, s.translate_int8,
                          s.translate_budget_ms, s.torch_threads),
                         (None, True, 0, 6))

    def test_junk_fails_loudly(self):
        for name, value in (("BASILISK_TRANSLATE_BEAMS", "many"),
                            ("BASILISK_TRANSLATE_BUDGET_MS", "-1"),
                            ("BASILISK_TORCH_THREADS", "2.5")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Settings.from_env({name: value}, cwd=Path("/tmp"))


if __name__ == "__main__":
    unittest.main()
