import csv
import json
import subprocess
import tempfile
import unittest
from array import array
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

from weightstream import codec, runner, storage
from weightstream.planner import Hardware, choose, plan

PC = Hardware("Windows", 12, 16384, 10650, "Example", 8192, 7760, 2, 16384, 8.9)


class Policy(unittest.TestCase):
    def test_bounds(self):
        for key, value in dict(
            system="Linux",
            capability=7.5,
            free_vram_mib=5600,
            utilization=35,
            available_mib=4300,
            disk_free_mib=1024,
        ).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                plan(replace(PC, **{key: value}))

    def test_memory_and_cpu(self):
        p = plan(PC)[0]
        self.assertEqual((p.name, p.double, p.single, p.workers), ("balanced", 3, 19, 4))
        for ram in (4608, 6000, 9500, 10650, 16000, 60000):
            for p in plan(replace(PC, available_mib=ram, cpu_threads=2)):
                self.assertEqual(p.workers, 1)
                self.assertTrue(0 <= p.double <= 8 - 2 * p.ring)
                self.assertTrue(0 <= p.single <= 24 - 2 * p.ring)
                self.assertLessEqual(p.units * (304 if p.dense else 324), ram)

    def test_tiers(self):
        self.assertEqual(len(plan(replace(PC, free_vram_mib=6000))), 1)
        big = plan(replace(PC, vram_mib=32000, free_vram_mib=30000))
        self.assertIn("gpu-activations", [p.name for p in big])
        self.assertEqual(big[0].ring, 0)

    def test_selection(self):
        def row(name, times, status="ok"):
            return dict(name=name, status=status, seconds=times)

        bad = [
            row("a", [1, 1], "timeout"),
            row("b", [float("nan"), 1]),
            row("c", [-1, 1]),
            row("d", [1]),
            row("e", [1, float("inf")]),
            row("f", [1, 1], "failed"),
        ]
        with self.assertRaises(ValueError):
            choose(bad)
        self.assertEqual(
            choose(bad + [row("stalls", [2, 2, 29]), row("steady", [6, 6, 6])]),
            "steady",
        )

    def test_replay(self):
        replay = json.loads(files("weightstream").joinpath("replay.json").read_text())
        with (Path(__file__).parents[1] / "benchmarks" / "steps.csv").open() as f:
            data = list(csv.DictReader(f))
        for name, times in replay.items():
            self.assertEqual(
                times, [float(row["seconds"]) for row in data if row["profile"] == name]
            )


class Native(unittest.TestCase):
    def test_every_bf16_word_in_every_lane(self):
        # Sparse outliers force the side stream, including NaNs and signed zeros.
        for lane in range(8):
            words = array("H", [0x3C00]) * (16 * 65536)
            words[lane::16] = array("H", range(65536))
            raw = words.tobytes()
            for kind in ("codec", "hot"):
                with self.subTest(lane=lane, kind=kind):
                    body, fallback = codec.encode(raw, kind)
                    self.assertFalse(fallback)
                    self.assertEqual(codec.decode(body, len(raw), kind), raw)
                    with self.assertRaises(ValueError):
                        codec.decode(body[:-1], len(raw), kind)

    def test_fallback(self):
        for kind in ("hot", "codec"):
            data = b"\xff" * 8192
            self.assertEqual(codec.encode(data, kind), (data, True))
            with self.assertRaises(ValueError):
                codec.encode(data[:-1], kind)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            source = folder / "weights"
            source.write_bytes(b"\x00\x3c" * 8192 + b"\xff" * 8192)
            regions = [(0, 16384), (16384, 8192)]
            storage.write_cache(source, folder, regions)
            data = storage.load_cache(source, folder, regions)
            self.assertGreater(data["0"]["parts"][0][2], 0)
            self.assertEqual(data["16384"]["parts"][0][2], 0)
            with self.assertRaises(FileExistsError):
                storage.write_cache(source, folder, regions)
            manifest = folder / "blocks.json"
            original = manifest.read_text()
            bad = json.loads(original)
            bad["blocks"]["0"]["parts"][0][0] = 4096
            manifest.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                storage.load_cache(source, folder, regions)
            manifest.write_text(original)
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                storage.load_cache(source, folder, regions)


class Run(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "recipe.toml"
        self.file.write_text('model="m"\nvae="v"\ndataset="d"\nwork_dir="run"\n')
        for s in ("m", "v", "d"):
            (self.root / s).write_bytes(b"data")
        with patch.object(runner, "spans"):
            self.cfg = runner.read_recipe(self.file)
        self.profiles = plan(PC)

    def test_header(self):
        path = self.cfg.model
        for dtype, end in (("BF16", 4), ("F16", 4), ("BF16", 6)):
            h = json.dumps({"x": {"dtype": dtype, "shape": [2], "data_offsets": [0, end]}}).encode()
            h += b" " * (len(h) % 2)
            path.write_bytes(len(h).to_bytes(8, "little") + h + b"\x00" * 4)
            if dtype == "BF16" and end == 4:
                self.assertEqual(storage.header(path)[0], len(h) + 8)
            else:
                with self.assertRaises(ValueError):
                    storage.header(path)
            with self.assertRaises(ValueError):
                storage.spans(path)

    def test_config(self):
        self.assertEqual(self.cfg.model, self.root.resolve() / "m")
        with self.assertRaises(ValueError):
            runner.read_recipe(self.file)
        self.file.write_text(self.file.read_text() + "gpu=-1\n")
        with self.assertRaisesRegex(ValueError, "training parameters"):
            runner.read_recipe(self.file)

    def test_recipe_invariant(self):
        for p in self.profiles:
            for count in (0, 4):
                args = runner.command(self.cfg, p, self.root, count)
                for flag, value in {
                    "mixed_precision": "bf16",
                    "network_dim": "32",
                    "network_alpha": "32",
                    "seed": "42",
                    "learning_rate": "0.0001",
                    "optimizer_type": "adamw8bit",
                    "max_train_steps": "6" if count else "2000",
                }.items():
                    self.assertEqual(args[args.index("--" + flag) + 1], value)

    @patch.object(runner, "check_environment")
    @patch.object(runner, "gpu_uuid", return_value="GPU-demo")
    @patch.object(runner, "detect", return_value=replace(PC, disk_free_mib=5000))
    def test_calibration(self, detect, uuid, environment):
        def fake(cfg, p, folder, cache, count, timeout, uuid, run=None):
            self.assertFalse(cache)
            if p.name == "balanced":
                return {"name": p.name, "status": "failed"}
            return {
                "name": p.name,
                "status": "ok",
                "steps": count + 1 if count else cfg.steps,
                "seconds": [2 if p.name == "compact" else 3] * count,
            }

        with patch.object(runner, "isolated", side_effect=fake):
            report, winner = runner.optimize(self.cfg, 3, 10)
            self.assertEqual(len(report["trials"]), len(plan(PC)))
            self.assertEqual(winner, "compact")
            self.assertEqual(runner.train(self.cfg)["name"], winner)
            with self.assertRaises(FileExistsError):
                runner.optimize(self.cfg, 3, 10)
            uuid.return_value = "GPU-other"
            with self.assertRaisesRegex(ValueError, "GPU changed"):
                runner.train(self.cfg)
            self.cfg.dataset.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Recipe"):
                runner.train(self.cfg)

    def test_allocator_in_all_workers(self):
        import os

        with patch.dict(
            os.environ, {"PYTORCH_ALLOC_CONF": "old", "PYTORCH_CUDA_ALLOC_CONF": "legacy"}
        ):
            for name, count, run in (
                ("probe", 3, None),
                ("train", 0, {"start": 0}),
                ("resume", 0, {"start": 2}),
            ):
                with patch.object(
                    runner.subprocess, "run", side_effect=subprocess.TimeoutExpired("test", 1)
                ) as launch:
                    try:
                        runner.isolated(
                            self.cfg,
                            self.profiles[0],
                            self.root / name,
                            False,
                            count,
                            1,
                            "GPU",
                            run,
                        )
                    except subprocess.TimeoutExpired:
                        self.assertEqual(count, 0)
                    env = launch.call_args.kwargs["env"]
                    self.assertEqual(
                        env["PYTORCH_ALLOC_CONF"], "backend:native,roundup_power2_divisions:16"
                    )
                    self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", env)
            self.assertEqual(os.environ["PYTORCH_ALLOC_CONF"], "old")
            default = replace(self.cfg, allocator="default")
            self.assertNotEqual(self.cfg.signature(), default.signature())
            with patch.object(runner.subprocess, "run") as call:
                runner.isolated(
                    default, self.profiles[0], self.root / "control", False, 3, 1, "GPU"
                )
                for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
                    self.assertNotIn(key, call.call_args.kwargs["env"])

    def test_invalid_allocator(self):
        self.file.write_text(self.file.read_text() + 'allocator="unknown"\n')
        with self.assertRaisesRegex(ValueError, "training parameters"):
            runner.read_recipe(self.file)

    def test_timeout(self):
        with patch.object(
            runner.subprocess, "run", side_effect=subprocess.TimeoutExpired("test", 1)
        ):
            data = runner.isolated(
                self.cfg, self.profiles[0], self.root / "test", False, 3, 1, "GPU-1"
            )
            self.assertEqual(data["status"], "timeout")

    def test_no_false_success(self):
        with patch.object(runner.subprocess, "run"):
            result = runner.isolated(
                self.cfg, self.profiles[0], self.root / "test", False, 3, 1, "GPU-1"
            )
            self.assertEqual(result["status"], "incomplete")
