"""Check forward-only placement, overlap traversal and complete cache safety on CPU."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weightstream import inference
from weightstream.cli import parser
from weightstream.storage import read_index


class Placement(unittest.TestCase):
    def test_adaptive_observation(self):
        p, fixed = inference.placement(8975, 7079, 1)
        self.assertEqual((p.double, p.single, fixed), (3, 16, 3))

    def test_fixed_observation(self):
        p, fixed = inference.placement(7157, 7079, 1, units=16, gpu_cap=2)
        self.assertEqual((p.double, p.single, fixed), (2, 12, 2))

    def test_headroom_and_caps(self):
        self.assertEqual(inference.placement(100, 100, 1)[0].units, 0)
        self.assertEqual(inference.placement(100000, 7000, 12)[1], 0)
        self.assertEqual(inference.placement(100000, 9000, 1)[0].units, 25)
        for units in range(26):
            profile, fixed = inference.placement(9000, 9000, 1, units=units)
            self.assertEqual(profile.units, units)
            self.assertLessEqual(profile.single, 24 - fixed)
            self.assertLessEqual(profile.double, 4)

    def test_boundaries(self):
        for units, cap, images in [(-1, 0, 1), (26, 0, 1), (1, 4, 1), (1, 0, 13)]:
            with self.assertRaises(ValueError):
                inference.placement(6400, 8000, images, units=units, gpu_cap=cap)

    def test_forward_wrap(self):
        self.assertEqual(list(inference.forward_order(2, 4)), [3, 0, 1])
        self.assertEqual(list(inference.forward_order(3, 4)), [0, 1, 2])

    def test_host_prefers_uncompressed_ranks(self):
        self.assertEqual(inference.host_ranks([0, 2, 3, 5], 2, {0, 3}), {1, 3})
        self.assertEqual(inference.host_ranks([0, 3, 5], 1, {0, 3, 5}), {0})
        with self.assertRaises(ValueError):
            inference.host_ranks([0], 2, set())


class CompleteCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "fixture"
        self.model.write_bytes(bytes(range(256)) * 512)
        self.dest = self.model.parent / "cache"
        self.layout = {i: (4096 * i, 4096) for i in range(32)}
        self.enterContext(patch.object(inference, "spans", return_value=self.layout))

    def test_public_cli(self):
        opts = parser().parse_args(["pack-inference", str(self.model), str(self.dest)])
        self.assertEqual((opts.model, opts.dest, opts.reserve_gib), (self.model, self.dest, 10))

    def test_complete_cache_and_no_overwrite(self):
        with patch("weightstream.storage.encode", side_effect=lambda raw, kind: (raw, True)):
            inference.build_cache(self.model, self.dest, 0)
        blocks, kind = read_index(self.model.resolve(), self.dest, list(self.layout.values()))
        self.assertEqual((kind, len(blocks)), ("hot", 32))
        self.assertEqual((self.dest / "blocks.bin").read_bytes(), self.model.read_bytes())
        with self.assertRaises(FileExistsError):
            inference.build_cache(self.model, self.dest)

    def test_disk_reserve(self):
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=1000)):
            with self.assertRaises(OSError):
                inference.build_cache(self.model, self.dest)
        self.assertFalse(self.dest.exists())

    def test_failed_build_stays_unpublished(self):
        with patch.object(inference, "write_cache", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                inference.build_cache(self.model, self.dest, 0)
        self.assertFalse(self.dest.exists())
