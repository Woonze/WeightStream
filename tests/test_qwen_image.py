"""Qwen-Image probes without weights, network, or a WanGP install."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weightstream.qwen_image import Probe, budget, difference, validate


def request(**changes):
    return dict(
        {"model_type": "qwen_image_21_7B", "image_mode": 1, "seed": 4, "num_inference_steps": 2},
        **changes,
    )


def sample(output="abc"):
    return {
        "expected": 2,
        "task": "same",
        "steps": [{"digest": "a"}, {"digest": "b"}],
        "output": output,
    }


class Tests(unittest.TestCase):
    def test_validate(self):
        validate(request())
        for fields in [
            {"seed": -1},
            {"custom_settings": {"qwen21_kv_cache": "INT8_RAM"}},
            {"model_type": "other"},
            {"image_mode": 2},
            {"activated_loras": ["abc"]},
            {"batch_size": 2},
            {"skip_steps_cache_type": "tea"},
            {"repeat_generation": 2},
            {"sample_solver": "viggle_v02"},
            {"num_inference_steps": 1},
        ]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate(request(**fields))

    def test_budget(self):
        self.assertEqual(100, budget(2400, 1, False))
        self.assertEqual(4096, budget(19000, 2, False))
        self.assertLess(budget(6800, 2, True), budget(6800, 1, True))
        self.assertLess(budget(6800, 1, True), budget(6800, 1, False))

    def test_diff(self):
        self.assertIsNone(difference(sample(), sample()))
        b = sample()
        b["steps"][1]["digest"] = "c"
        self.assertEqual(difference(sample(), b), 2)
        self.assertEqual(difference(sample(), sample("def")), "output")
        for fields in [{"task": "different"}, {"expected": 3}, {"steps": []}, {"output": None}]:
            with self.assertRaises(ValueError):
                difference(sample(), dict(sample(), **fields))

    def fake(self, folder, mode="prefix16", fail=False):
        original = lambda *args: False
        runtime = SimpleNamespace(joint_pass_useful=original)
        settings = {}
        made = []

        def mk(blocks, **kw):
            made.append(kw)
            return SimpleNamespace(layer_caches=[SimpleNamespace(quantize=kw["quantize"])])

        class Model:
            config = SimpleNamespace(causal_condition=True)

        class Pipeline:
            transformer = Model()

            def generate(
                self,
                prompt,
                sampling_steps=2,
                batch_size=1,
                input_masks=None,
                guide_scale=4,
                custom_settings=None,
                callback=None,
                joint_pass=True,
            ):
                if fail:
                    raise LookupError("abort")
                if custom_settings and custom_settings.get("qwen21_kv_cache"):
                    for _ in range(2):
                        mod.QwenImage21KVCache(32, quantize=True)
                callback(4, None, True, progress_title="Encoding Text Prompts")
                callback(-1, None, True)
                for i in range(sampling_steps):
                    runtime.joint_pass_useful(self.transformer, 3, 5, 2)
                    callback(i, str(i), False)
                callback(0, None, True, progress_title="VAE Decoding")
                return "result"

        mod = SimpleNamespace(Qwen21Pipeline=Pipeline, QwenImage21KVCache=mk, runtime=runtime)
        trace = Path(folder) / "trajectory.json"
        probe = Probe(mode, request(), trace)
        probe.pipeline(mod)
        reader = []
        with patch("weightstream.qwen_image.tensor_digest", side_effect=lambda x: x):
            try:
                result = Pipeline().generate(
                    "prompt",
                    custom_settings=settings,
                    callback=lambda *x, **kw: reader.append(x[0]),
                )
            finally:
                self.assertIs(runtime.joint_pass_useful, original)
        self.assertEqual(settings, {})
        self.assertEqual(reader, [4, -1, 0, 1, 0])
        self.assertEqual(result, "result")
        audit = json.loads(trace.read_text())
        self.assertEqual(audit["output"], "result")
        self.assertEqual(audit["pairs"], 2 if mode in ("resident", "prefix16") else 0)
        self.assertEqual(len(made), 2 if mode == "prefix16" else 0)
        for kw in made:
            self.assertFalse(kw["quantize"])
            self.assertTrue(kw["ram"])

    def test_hook(self):
        for mode in ("stock", "native", "budget", "resident", "prefix16"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                self.fake(folder, mode)

    def test_abort(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(LookupError):
            self.fake(folder, fail=True)
