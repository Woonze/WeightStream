"""Small independent H3 fixtures. No WanGP checkout, GPU, photos or videos required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from weightstream.video import (
    Schedule,
    attach,
    cache_prompts,
    prompt_key,
    read,
    stamp,
    validate,
)

try:
    import safetensors.torch  # noqa: F401
    import torch
except ModuleNotFoundError:
    torch = None


def task(**changes):
    base = {
        "model_type": "minimax_h3_ref2va",
        "num_inference_steps": 20,
        "sample_solver": "euler",
        "batch_size": 1,
        "repeat_generation": 1,
        "image_start": "first.png",
        "image_refs": ["ref.png"],
        "video_prompt_type": "I",
        "image_prompt_type": "S",
        "seed": 10,
    }
    return {**base, **changes}


class Scope(unittest.TestCase):
    def test_seed_variants(self):
        for seed in [0, 123, 9403]:
            validate(task(seed=seed))

    def test_unsupported(self):
        for option in [
            {"activated_loras": ["abc"]},
            {"num_inference_steps": 19},
            {"self_refiner_setting": 1},
            {"custom_sigmas": "XYZ"},
            {"sample_solver": "heun"},
            {"seed": -1},
            {"batch_size": 2},
            {"image_end": "test"},
            {"skip_steps_cache_type": "tea"},
            {"model_type": "image"},
            {"image_refs": []},
            {"repeat_generation": 2},
        ]:
            with self.subTest(option=option), self.assertRaises(ValueError):
                validate(task(**option))
        with self.assertRaises(ValueError):
            validate([task()])

    def test_conditioning_identity(self):
        native = ("model", "bf16", "clouds", b"frame")
        k = prompt_key("runtime", native)
        self.assertNotEqual(k, prompt_key("other", native))
        for i, v in enumerate(("other", "fp32", "trees", b"other")):
            item = list(native)
            item[i] = v
            self.assertNotEqual(k, prompt_key("runtime", item))

    def test_stamp(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "testfile"
            p.write_bytes(b"one")
            initial = stamp(p)
            self.assertNotIn(td, repr(initial))
            p.write_bytes(b"changed")
            self.assertNotEqual(initial, stamp(p))

    def test_no_overwrite_and_no_partial_publication(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "cache"
            s = Schedule(folder, "record", "signature")
            with self.assertRaises(ValueError):
                s.finish()
            with self.assertRaises(FileExistsError):
                Schedule(folder, "record", "signature")
            with self.assertRaises(FileNotFoundError):
                Schedule(folder, "replay", "signature")

    def test_manifest_count(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "manifest.json").write_text('{"tables":["f"],"signature":"s"}')
            with self.assertRaises(ValueError):
                Schedule(folder, "replay", "s")


@unittest.skipUnless(torch is not None, "Install Torch and safetensors")
class CacheTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.folder = Path(td.name) / "test"
        self.x = torch.tensor([[0.0, 0.125], [1.0, -2.0]])
        self.val = torch.arange(72, dtype=torch.bfloat16).reshape(6, 12)

    def fresh(self, mode="replay", sig="s"):
        return Schedule(self.folder, mode, sig, steps=2, blocks=3)

    def record(self):
        s = self.fresh("record")
        for t in range(2):
            for i in range(3):
                s.capture(i, self.x + t, (self.val + i + t).chunk(6, dim=-1))
        s.finish()

    def test_exact_step_and_block_outputs(self):
        self.record()
        s = self.fresh()
        for t in range(2):
            for i in range(3):
                parts = s.replay(i, self.x + t, 2)
                self.assertEqual(len(parts), 6)
                result = torch.cat(parts, dim=-1)
                self.assertEqual(result.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(result, self.val + i + t))
        s.finish()
        with self.assertRaises(ValueError):
            s.replay(0, self.x, 2)

    def test_all_layers_checked_including_negative_zero(self):
        self.record()
        for j in range(3):
            s = self.fresh()
            alt = self.x.clone()
            alt[0, 0] = -0.0
            with self.assertRaisesRegex(ValueError, "input changed"):
                for i in range(3):
                    s.replay(i, alt if i == j else self.x, 2)

    def test_layout_order_and_signature(self):
        self.record()
        with self.assertRaises(ValueError):
            self.fresh(sig="other")
        for x in [self.x.double(), self.x[:1]]:
            with self.assertRaises(ValueError):
                self.fresh().replay(0, x, 2)
        with self.assertRaises(ValueError):
            self.fresh().replay(1, self.x, 2)
        with self.assertRaises(ValueError):
            self.fresh().replay(0, self.x, 7)

    def test_corruption(self):
        self.record()
        path = self.folder / "0.safetensors"
        b = path.read_bytes()
        path.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "Checksum"):
            self.fresh().replay(0, self.x, 2)

    def test_install_forward_hook(self):
        class Projection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden = 2
                self.linear = torch.nn.Linear(2, 36)

            def forward(self, x):
                return self.linear(x).view(-1, 12).chunk(6, dim=-1)

        a = Projection()
        s = Schedule(self.folder, "record", "s", 1, 1)
        attach(a, s, 0)
        expected = a(self.x)
        s.finish()
        b = Projection()
        r = Schedule(self.folder, "replay", "s", 1, 1)
        attach(b, r, 0)
        self.assertFalse(hasattr(b, "linear"))
        actual = b(self.x)
        r.finish()
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(expected, actual, strict=True)))

    def test_prompt_hit_and_miss(self):
        stub = Mock(return_value=(self.x, torch.arange(3)))

        class Pipe:
            fixed_prompt = None
            h3_image = False
            device = "cpu"
            _encode_prompt = stub

            def _prompt_cache_key(self, text, frame):
                return "h3", "torch.float32", text, frame

        cache_prompts(Pipe, self.folder, lambda: "sig")
        p = Pipe()
        p._encode_prompt("a", b"0")
        context, tags = p._encode_prompt("a", b"0")
        self.assertEqual(stub.call_count, 1)
        self.assertTrue(torch.equal(context, self.x))
        self.assertTrue(torch.equal(tags, torch.arange(3)))
        p._encode_prompt("a", b"1")
        p._encode_prompt("b", b"0")
        self.assertEqual(stub.call_count, 3)
        for file in self.folder.glob("*.json"):
            self.assertEqual(set(read(file)), {"key", "sha256"})
