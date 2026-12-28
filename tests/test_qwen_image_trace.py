"""Exercise numerical publication checks using metadata only."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from weightstream.qwen_image_check import compare, read_trace

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "photo_analysis", ROOT / "benchmarks/analyze_qwen_image.py"
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "benchmarks/qwen_image.json").read_text(encoding="utf-8"))

    def test_examples(self):
        rows = analysis.audit(self.data)
        self.assertAlmostEqual(rows["b0-b1"][1], 3.62846, places=4)
        self.assertAlmostEqual(rows["b2-b3"][1], 1.62206, places=4)
        self.assertTrue(rows["b2-b3"][0])
        self.assertFalse(rows["b1-b3"][0])
        self.assertFalse(rows["a0-a2"][0])
        self.assertFalse(rows["a0-d0"][0])
        self.assertTrue(rows["c0-c2"][0])

    def test_reject_incomplete_or_corrupt_data(self):
        for field in ("short", "dropped", "drift", "prefix", "nan", "wrong_time", "mismatch"):
            d = copy.deepcopy(self.data)
            b = d["runs"]["b1"]
            if field == "short":
                b["steps"].pop()
            if field == "dropped":
                b["forced_pairs"] -= 1
            if field == "drift":
                d["comparison"]["b0-b1"]["same_rgb"] = False
            if field == "prefix":
                d["comparison"]["a0-a2"]["first_difference"] = None
            if field == "nan":
                b["steps"][1] = float("nan")
            if field == "wrong_time":
                b["seconds"] = 1.5
            if field == "mismatch":
                d["comparison"]["b0-b1"]["same_steps"][1] = False
            with self.subTest(field=field), self.assertRaises(ValueError):
                analysis.audit(d)

    def test_full_series(self):
        path = ROOT / "benchmarks/photo_series.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        results = analysis.audit_series(data, self.data)
        self.assertAlmostEqual(results["flux2_batch"], self.data["flux2"]["wall_s"] / 8)
        for field in ("short", "unpaired", "time", "precision", "cache", "refs"):
            d = copy.deepcopy(data)
            if field == "short":
                d["k"].pop()
            if field == "unpaired":
                d["q"][2]["compare"] = "b1"
            if field == "time":
                d["q"][4]["step_times"][2] += 1
            if field == "precision":
                d["extras"]["f3_bf16"]["precision"] = "int8"
            if field == "cache":
                d["q"][3]["step_times"].pop()
            if field == "refs":
                d["f3"][0]["refs"] = 2
            with self.subTest(field=field), self.assertRaises(ValueError):
                analysis.audit_series(d, self.data)

    def test_check_decoded_pixels_and_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "ref", Path(tmp) / "new"
            t = {
                "expected": 2,
                "steps": [{"digest": "1" * 64}, {"digest": "2" * 64}],
                "task": "a" * 64,
                "output": "b" * 64,
            }
            for p in (left, right):
                p.mkdir()
                (p / "trajectory.json").write_text(json.dumps(t), encoding="utf-8")
            with patch("weightstream.qwen_image_check.rgb", return_value=b"same"):
                self.assertTrue(compare(left, right)["exact"])
                with self.assertRaises(ValueError):
                    compare(left, left)
            with patch("weightstream.qwen_image_check.rgb", side_effect=[b"same", b"new"]):
                self.assertFalse(compare(left, right)["exact"])
            t["steps"][0]["digest"] = "c" * 64
            (right / "trajectory.json").write_text(json.dumps(t), encoding="utf-8")
            with patch("weightstream.qwen_image_check.rgb", return_value=b"same"):
                result = compare(left, right)
                self.assertFalse(result["exact"])
                self.assertEqual(result["first_difference"], 1)

    def test_bad_trace_metadata(self):
        valid = {
            "mode": "resident",
            "expected": 2,
            "pairs": 2,
            "task": "a" * 64,
            "output": "b" * 64,
            "steps": [{"digest": "1" * 64}, {"digest": "2" * 64}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectory.json"
            path.write_text(json.dumps(valid), encoding="utf-8")
            self.assertEqual(read_trace(path.parent), valid)
            for bad in [
                {"pairs": 1},
                {"steps": []},
                {"output": None},
                {"task": "?" * 64},
                {"steps": [{"digest": None}, {}]},
                {"steps": [None, None]},
            ]:
                path.write_text(json.dumps({**valid, **bad}), encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    read_trace(path.parent)
