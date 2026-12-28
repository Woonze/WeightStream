from dataclasses import replace
from unittest import TestCase

from weightstream.dispatch import Demand, Snapshot, Usage, forecast, hold, select


class DispatchTests(TestCase):
    def setUp(self):
        self.free = Snapshot(6100, 4000, 32000, 512, 8000, 4)
        self.need = Demand(5200, 2500, 20000, 3000)
        self.past = Usage("img-1", 123, 5811, 20000, 550)

    def test_exact_capacity(self):
        self.assertEqual(hold(Snapshot(5200, 2500, 20000, 384, 3000, 64), self.need), "")

    def test_each_floor_blocks(self):
        for key in ("system_disk", "work_disk", "ram", "commit", "vram"):
            with self.subTest(key=key):
                reduced = replace(self.free, **{key: getattr(self.need, key) - 1})
                self.assertEqual(hold(reduced, self.need), key)

    def test_missing_telemetry(self):
        for s in (None, replace(self.free, utilization=-1), replace(self.free, ram=float("nan"))):
            self.assertEqual(hold(s, self.need), "telemetry")

    def test_external_queue_overrides_free_memory(self):
        s = replace(self.free, occupied=("worker",))
        self.assertEqual(hold(s, self.need), "external")

    def test_busy_gpu(self):
        self.assertEqual(hold(replace(self.free, utilization=65), self.need), "gpu_busy")

    def test_negative_request_rejected(self):
        with self.assertRaises(ValueError):
            hold(self.free, replace(self.need, commit=-1))

    def test_priority_over_affinity(self):
        self.assertEqual(select([(1, "a", 9), (2, "b", 8)], "a"), 8)

    def test_affinity_with_no_reorder_on_ties(self):
        ready = [(1, "b", 1), (1, "a", 2), (1, "a", 3)]
        self.assertEqual(select(ready, "a"), 2)
        self.assertEqual(select(ready), 1)
        self.assertIsNone(select([]))

    def test_no_history_from_a_different_profile(self):
        self.assertEqual(forecast("img-2", self.need, [self.past]), (self.need, None))

    def test_repeated_peak_raises_threshold_without_relaxing_others(self):
        rows = [self.past, replace(self.past, seconds=100, vram=5777)]
        new, eta = forecast("img-1", self.need, rows)
        self.assertEqual(new, replace(self.need, vram=5777))
        self.assertEqual(eta, 111.5)

    def test_one_outlier_or_a_single_run(self):
        row = replace(self.past, vram=8000)
        self.assertEqual(forecast("img-1", self.need, [row]), (self.need, 123))
        new, _ = forecast("img-1", self.need, [row, self.past, self.past])
        self.assertEqual(new.vram, self.past.vram)

    def test_bounded_history(self):
        rows = [replace(self.past, seconds=n) for n in range(1, 11)]
        self.assertEqual(forecast("img-1", self.need, rows)[1], 6.5)

    def test_bad_history(self):
        with self.assertRaises(ValueError):
            forecast("img-1", self.need, [replace(self.past, seconds=float("nan"))])
