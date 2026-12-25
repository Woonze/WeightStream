import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from weightstream import runner, storage
from weightstream.codec import decode
from weightstream.locality import LEGACY, disk_visits, host_blocks, priorities
from weightstream.planner import Hardware, Profile, plan
from weightstream.worker import counters

PC = Hardware("Windows", 12, 16384, 10650, "Example", 8192, 7760, 2, 16384, 8.9)
P = plan(PC)[0]


class Locality(unittest.TestCase):
    def test_reference(self):
        visits = disk_visits(P)
        self.assertEqual(len(visits), 10)
        self.assertEqual(sum(visits.values()), 12)
        self.assertEqual(set(LEGACY) - set(visits), {("single", i) for i in [7, 12, 17]})
        self.assertEqual(set(visits) - set(LEGACY), {("double", 1), ("double", 7), ("single", 23)})
        self.assertEqual(set(priorities(plan(PC))[:2]), {("double", 2), ("single", 2)})
        self.assertEqual(set(priorities(plan(PC))[:10]), set(visits))

    def test_allocations(self):
        for ring in (1, 2):
            for d in range(9 - 2 * ring):
                for s in range(25 - 2 * ring):
                    p = Profile("sim", ring, d, s, 16, 2, True)
                    self.assertEqual(len(host_blocks(p, "double")), d)
                    self.assertEqual(len(host_blocks(p, "single")), s)
                    v = disk_visits(p)
                    self.assertEqual(sum(v.values()), 2 * (32 - 2 * ring - d - s))
                    self.assertEqual(len(v), 32 - d - s)

    def test_resident(self):
        self.assertFalse(priorities([replace(P, ring=0)]))
        self.assertEqual(counters([])["packed_mib"], 0)

    def test_budget_and_decoder(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "weights"
            raw = b"\x00\x3c" * 8192
            model.write_bytes(raw + b"\xff" * 16384 + raw)
            # A fully incompressible region can pass the minimum size estimate.
            # Skip that block, then place the next smaller compressed block.
            regions = [(16384, 16384), (0, 16384), (32768, 16384)]
            storage.write_cache(model, root, regions, "hot", 12288)
            blocks, kind = storage.read_index(model, root, regions, subset=True)
            self.assertEqual(kind, "hot")
            self.assertEqual(set(blocks), {"0"})
            pos, n, size, _ = blocks["0"]["parts"][0]
            self.assertEqual(pos, 0)
            self.assertEqual(n, 12288)
            self.assertEqual(decode((root / "blocks.bin").read_bytes()[:size], len(raw), kind), raw)
            with self.assertRaises(ValueError):
                storage.read_index(model, root, regions[:1], subset=True)

    def test_partial_rollback(self):
        with tempfile.TemporaryDirectory() as td, patch.object(storage, "UNIT", 16384):
            root = Path(td)
            model = root / "weights"
            model.write_bytes(b"\x00\x3c" * 8192 + b"\xff" * 16384 + b"\x00\x3c" * 8192)
            regions = [(0, 32768), (32768, 16384)]
            m = storage.write_cache(model, root, regions, "hot", 24576)
            self.assertEqual(m["size"], 12288)
            self.assertEqual(m["blocks"]["32768"]["parts"][0][0], 0)
            storage.read_index(model, root, regions, subset=True)


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        f = root / "input"
        f.write_bytes(b"fixture")
        self.cfg = runner.Recipe(f, f, f, root / "run")

    def test_busy_before_write(self):
        with (
            patch.object(runner, "detect", return_value=replace(PC, utilization=100)),
            patch.object(runner, "isolated") as proc,
        ):
            with self.assertRaisesRegex(ValueError, "GPU busy"):
                runner.compare(self.cfg, 3, 120)
            proc.assert_not_called()
            self.assertFalse(self.cfg.work_dir.exists())

    def test_device_claimed_during_pack(self):
        with (
            patch.object(runner, "detect", return_value=replace(PC, free_vram_mib=400)),
            patch.object(runner, "gpu_uuid", return_value="gpu"),
        ):
            with self.assertRaisesRegex(ValueError, "GPU busy"):
                runner.recheck(self.cfg, P, "gpu")

    @patch.object(runner, "detect", return_value=PC)
    def test_order_and_cleanup(self, detect):
        seen = []

        def fake(cfg, p, folder, cache, count, timeout, uuid):
            self.assertEqual(p, P)
            self.assertEqual(cfg.seed, self.cfg.seed)
            self.assertTrue(cache)
            self.assertTrue(cfg.work_dir.exists())
            seen.append(cfg.work_dir)
            return {
                "name": p.name,
                "status": "ok",
                "seconds": [2 if cfg.cache_policy == "adaptive" else 3] * count,
            }

        with (
            patch.object(runner, "prepare", return_value=(PC, plan(PC), "gpu")),
            patch.object(runner, "build_cache", side_effect=lambda *a: {}),
            patch.object(runner, "gpu_uuid", return_value="gpu"),
            patch.object(runner, "isolated", side_effect=fake),
        ):
            r = runner.compare(self.cfg, 3, 60, reverse=True)
            self.assertEqual(list(r["trials"]), ["adaptive", "legacy"])
            self.assertEqual(r["speedup"], 1.5)
            self.assertFalse(any(f.exists() for f in seen))
            self.assertTrue((self.cfg.work_dir / "comparison.json").exists())
            self.assertFalse((self.cfg.work_dir / "selection.json").exists())

    @patch.object(runner, "detect", return_value=PC)
    def test_failed_comparison(self, detect):
        with (
            patch.object(runner, "prepare", return_value=(PC, plan(PC), "gpu")),
            patch.object(runner, "build_cache", side_effect=lambda *a: {}),
            patch.object(runner, "gpu_uuid", return_value="gpu"),
            patch.object(runner, "isolated", return_value={"name": "balanced", "status": "failed"}),
        ):
            with self.assertRaisesRegex(ValueError, "No complete"):
                runner.compare(self.cfg, 3, 60)
            result = json.loads((self.cfg.work_dir / "comparison.json").read_text())
            self.assertNotIn("speedup", result)
