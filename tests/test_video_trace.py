"""Regression checks for the published measurement tables."""

import importlib.util
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "benchmarks" / "analyze_video.py"
spec = importlib.util.spec_from_file_location("video_report", path)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class VideoTraces(unittest.TestCase):
    def setUp(self):
        self.runs = report.read("runs")
        self.steps = report.read("steps")

    def test_pairs(self):
        data = report.analyze(self.runs, self.steps)
        self.assertEqual(len(data), 16)
        self.assertEqual(data[9]["dimensions"], (704, 896, 124))
        self.assertEqual(data[2]["dimensions"], (480, 608, 124))
        self.assertAlmostEqual(data[1]["wall"] / data[2]["wall"], 1.8695, places=3)
        self.assertAlmostEqual(data[9]["wall"] / data[10]["wall"], 1.7432, places=3)
        self.assertAlmostEqual(data[9]["reads"], 27.78, places=2)
        self.assertAlmostEqual(data[10]["reads"], 14.46, places=2)
        self.assertEqual([data[i]["mode"] for i in [14, 15]], ["miss", "warm"])

    def test_corrupt_rows(self):
        for field, value in (("id", "17"), ("step", "8"), ("seconds", "nan"), ("read_gib", "-2")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = [dict(p) for p in self.steps]
                bad[0][field] = value
                report.analyze(self.runs, bad)

    def test_reject_unmatched_comparison(self):
        self.runs[1]["height"] = "900"
        with self.assertRaises(ValueError):
            report.analyze(self.runs, self.steps)
