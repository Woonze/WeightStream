"""Regression checks for the published measurement tables."""

import importlib.util
import json
import statistics
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "benchmarks" / "analyze_video.py"
spec = importlib.util.spec_from_file_location("video_report", path)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class VideoTraces(unittest.TestCase):
    def test_soundtrack_measurements(self):
        trial = json.loads(path.with_name("video_soundtrack.json").read_text(encoding="utf-8"))
        data = trial["measurements"]
        rows = data["steps"]
        self.assertEqual([r["step"] for r in rows], list(range(2, 20)))
        self.assertGreater(data["wall"], sum(r["seconds"] for r in rows))
        median = statistics.median(r["seconds"] for r in rows)
        self.assertEqual(round(median, 2), data["median_step"])
        self.assertEqual(round(statistics.mean(r["seconds"] for r in rows), 2), data["mean_step"])
        self.assertEqual(round(statistics.mean(r["read_gib"] for r in rows), 2), data["mean_reads"])
        for result in trial["audit"].values():
            calls = trial["setup"]["euler_steps"] * 50
            self.assertEqual(result["projection_calls"], calls)
            self.assertEqual(result["projection_rows"], calls * result["input_rows"][0] * 3)
            payload = result["rows_matching_step_one"] * result["projection_width"] * 6 * 2
            self.assertEqual(payload, result["matching_payload_bytes"])
            self.assertLess(payload, result["table_file_bytes"])
        review = trial["review"]
        self.assertEqual(
            trial["setup"]["frames"] - review["first_retained_frame"], review["retained_frames"]
        )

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
