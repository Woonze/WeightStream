"""Negative controls and CPU replay of the published trace and checkpoint panel."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import analyze_run as run
from benchmarks import panel


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = run.read_table(run.ROOT / "training_2000.csv", run.TRAIN_FIELDS)

    def test_training_replay(self):
        stats = run.training(self.trace)
        self.assertEqual(stats["all"]["n"], 1999)
        self.assertAlmostEqual(stats["all"]["total"], 46970.797, places=3)
        self.assertEqual(stats["all"]["median"], 23.406)
        self.assertEqual(stats["all"]["p95"], 24.156)
        self.assertEqual(stats["all"]["maximum"], 28.547)
        self.assertEqual((stats["allocated"], stats["reserved"]), (6091, 6692))
        self.assertEqual(stats["buckets"]["832x1248"]["n"], 349)

    def test_nearest_rank_p95(self):
        self.assertEqual(run.summarize(range(20, 0, -1))["p95"], 19)

    def test_truncation(self):
        with self.assertRaises(ValueError):
            run.training(self.trace[:-1])

    def test_repeated_id(self):
        self.reject(5, "step", "5")

    def test_warmup_is_not_a_zero_step(self):
        self.reject(0, "seconds", "0")

    def test_shape_drift(self):
        self.reject(0, "resolution", "1024x1024")

    def test_nonfinite_or_missing_measurements(self):
        for key, value in [
            ("seconds", ""),
            ("seconds", "inf"),
            ("seconds", "0"),
            ("average_loss", "nan"),
            ("host_wait_s", "-1"),
        ]:
            with self.subTest(key=key, value=value):
                self.reject(2, key, value)

    def test_inconsistent_peak(self):
        self.reject(3, "peak_reserved_mib", "1")

    def test_reject_unlisted_columns_and_ragged_rows(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.csv"
            for data in ("a,b,extra\n1,2,3", "a,b\n1,2,3", "a,b\n1"):
                path.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    run.read_table(path, ["a", "b"])

    def reject(self, index, key, value):
        rows = self.trace.copy()
        rows[index] = {**rows[index], key: value}
        with self.assertRaises(ValueError):
            run.training(rows)


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads(
            (run.ROOT.parent / "examples/scenes.json").read_text(encoding="utf-8")
        )

    def test_cases(self):
        panel.validate_cases(self.cases)
        self.assertEqual({c["name"]: c["seed"] for c in self.cases}, panel.SCENES)

    def test_duplicate_fields_and_unsafe_names(self):
        for key in ["name", "seed", "prompt"]:
            with self.subTest(key=key):
                cases = copy.deepcopy(self.cases)
                cases[-1][key] = cases[0][key]
                with self.assertRaises(ValueError):
                    panel.validate_cases(cases)
        for key, value in [("name", "../file"), ("seed", True), ("seed", -1), ("prompt", "  ")]:
            cases = copy.deepcopy(self.cases)
            cases[0][key] = value
            with self.assertRaises(ValueError):
                panel.validate_cases(cases)

    def test_both_branches_use_the_same_adapter(self):
        route = panel.routes(3)
        self.assertEqual(len(route), 24)
        for index in range(0, len(route), 2):
            adapter, scene = divmod(index // 2, 3)
            self.assertEqual(
                route[index : index + 2], [(adapter, scene, 0), (adapter, scene, scene + 1)]
            )

    def test_render_trace(self):
        rows = run.read_table(run.ROOT / "panel_timing.csv", panel.TIMING_FIELDS)
        panel.validate_timings(rows)
        for key, value in [
            ("iteration", "2"),
            ("seconds", "nan"),
            ("verified", "111"),
            ("peak_allocated_mib", "0"),
        ]:
            with self.assertRaises(ValueError):
                panel.validate_timings([{**rows[0], key: value}, *rows[1:]])

    def test_review_table(self):
        rows = run.read_table(run.ROOT / "panel_outputs.csv", panel.ROW_FIELDS)
        panel.validate_outputs(rows)
        for key, value in [
            ("seed", "12"),
            ("width", "512"),
            ("height", "512"),
            ("rgb_sd", "0"),
            ("rgb_sd", "nan"),
            ("order", "0"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                panel.validate_outputs([{**rows[0], key: value}, *rows[1:]])

    def test_missing_and_duplicate_render(self):
        rows = run.read_table(run.ROOT / "panel_outputs.csv", panel.ROW_FIELDS)
        with self.assertRaises(ValueError):
            panel.validate_outputs(rows[1:])
        with self.assertRaises(ValueError):
            panel.validate_outputs(rows[1:] + [rows[-1]])
