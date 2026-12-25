"""Tests for the shape policy with fixture datasets and no CUDA imports."""

import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from weightstream import coverage, runner
from weightstream.planner import Hardware, choose, plan

PC = Hardware("Windows", 12, 16384, 10650, "Example", 8192, 7760, 2, 16384, 8.9)
COUNTS = {(1024, 1024): 12, (912, 1136): 54, (832, 1248): 14}


class FixtureBatches:
    batch_size = 1

    def __init__(self):
        self.bucket_batch_indices = [(k, i) for k, n in COUNTS.items() for i in range(n)]

    def __getitem__(self, i):
        return self.bucket_batch_indices[i]

    def __len__(self):
        return len(self.bucket_batch_indices)

    def shuffle(self):
        self.bucket_batch_indices.reverse()


class Base:
    def _build_dataset(self, args):
        return (
            SimpleNamespace(datasets=[SimpleNamespace(batch_manager=FixtureBatches())]),
            None,
            None,
        )


class Trainer(Base):
    def scale_shift_latents(self, latents):
        return latents


class Sampling(unittest.TestCase):
    def test_schedule(self):
        for steps in (3, 4, 6, 12, 80):
            first, *order = coverage.schedule(COUNTS, steps)
            self.assertEqual(first, (912, 1136))
            self.assertEqual(len(order), steps)
            self.assertEqual(set(order), set(COUNTS))
            if steps >= 6:
                self.assertGreaterEqual(min(Counter(order).values()), 2)
        self.assertEqual(Counter(order), COUNTS)
        with self.assertRaises(ValueError):
            coverage.schedule(COUNTS, 2)

    def test_probe_shuffle_and_prefetch(self):
        trace = coverage.ShapeTrace()
        trainer = Trainer()
        with trace.track(Trainer, 6, True):
            group, _, _ = trainer._build_dataset(None)
            batches = group.datasets[0].batch_manager
            self.assertEqual(len(batches), 80)
            batches.shuffle()
            for step in range(1, 8):
                (w, h), index = batches[50 - step]
                latent = SimpleNamespace(shape=(1, 128, h // 16, w // 16))
                self.assertIs(trainer.scale_shift_latents(latent), latent)
                self.assertEqual(trace.current(step), f"{w}x{h}")
            self.assertEqual(batches[6], batches.source[6])
        self.assertNotIn("_build_dataset", vars(Trainer))
        self.assertEqual(trace.weights["1024x1024"], 12)

    def test_production_preserves_sampler(self):
        trace = coverage.ShapeTrace()
        with trace.track(Trainer, 0, True):
            group, _, _ = Trainer()._build_dataset(None)
            self.assertIsInstance(group.datasets[0].batch_manager, FixtureBatches)
        self.assertFalse(trace.weights)

    def test_missing_and_mismatched(self):
        trace = coverage.ShapeTrace()
        with self.assertRaises(RuntimeError):
            trace.current(1)
        with self.assertRaises(ValueError):
            coverage.breakdown(["a"], [3], {"a": 1, "b": 1})

    def test_weighted_selection(self):
        def make(name, times):
            return {
                "name": name,
                "status": "ok",
                "weighted": True,
                "seconds": times,
                "buckets": coverage.breakdown(["rare", "common"], times, {"rare": 1, "common": 9}),
            }

        rare = make("rare", [1, 6])
        common = make("common", [8, 4])
        self.assertLess(mean(rare["seconds"]), mean(common["seconds"]))
        self.assertEqual(choose([rare, common]), "common")
        self.assertAlmostEqual(coverage.score(common), 4.4)

    def test_guard_reversible(self):
        class Block:
            def __init__(self):
                self.enabled = True

            def enable_gradient_checkpointing(self, enabled):
                self.enabled = enabled

        blocks = [Block() for _ in range(24)]
        for tokens, number in [(4047, 16), (4096, 24), (4056, 16), (4608, 24)]:
            coverage.select_offload(blocks, tokens)
            self.assertEqual(sum(b.enabled for b in blocks), number)
        self.assertFalse(coverage.has_large(["832x1248", "912x1136"]))
        self.assertTrue(coverage.has_large(["1024x1024"]))

    def test_archived_observations(self):
        with (Path(__file__).parents[1] / "benchmarks" / "shape_trace.csv").open() as f:
            trace = list(csv.DictReader(f))
        self.assertEqual(len(trace), 159)
        self.assertEqual(sum(float(r["seconds"]) > 40 for r in trace), 24)
        inferred = [r for r in trace if r["inferred_bucket"]]
        self.assertEqual(len(inferred), 74)
        self.assertTrue(
            all(
                (r["inferred_bucket"] == "1024x1024") == (float(r["seconds"]) > 40)
                for r in inferred
            )
        )


class Pair(unittest.TestCase):
    def test_one_shared_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "input"
            f.write_bytes(b"fixture")
            cfg = runner.Recipe(f, f, f, root / "run", probe_sampling="coverage")

            def fake(probe, p, folder, enabled, count, timeout, uuid):
                self.assertTrue(enabled)
                times = [8 if p.name == "balanced" else 6, 4, 4]
                shapes = ["912x1136", "1024x1024", "832x1248", "912x1136"]
                return {
                    "name": p.name,
                    "status": "ok",
                    "seconds": times,
                    "shapes": shapes,
                    "weighted": True,
                    "buckets": coverage.breakdown(
                        shapes[1:], times, {coverage.key(*k): v for k, v in COUNTS.items()}
                    ),
                }

            with (
                patch.object(runner, "prepare", return_value=(PC, plan(PC), "gpu")),
                patch.object(runner, "build_cache", return_value={"file_bytes": 42}) as build,
                patch.object(runner, "recheck"),
                patch.object(runner, "isolated", side_effect=fake),
            ):
                result = runner.compare(cfg, 3, 200, axis="activations", reverse=True)
            self.assertEqual(build.call_count, 1)
            self.assertEqual(result["by_resolution"]["1024x1024"], [8, 6])
            self.assertAlmostEqual(result["speedup"], 4.6 / 4.3)
            self.assertTrue((cfg.work_dir / "comparison.json").exists())
            self.assertFalse((cfg.work_dir / "selection.json").exists())

    def test_no_ratio_for_mismatch(self):
        a = {"name": "balanced", "status": "ok", "seconds": [2, 3], "shapes": ["a", "b"]}
        b = dict(a, shapes=["b", "a"])
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            runner.finish_comparison(
                None, {"trials": {"a": {"result": a}, "b": {"result": b}}}, ("a", "b")
            )
