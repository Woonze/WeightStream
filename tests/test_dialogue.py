"""Offline sanity checks for the measured H3 trials and for the parity gate."""

import importlib.util
import json
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "dialogue", Path(__file__).resolve().parents[1] / "benchmarks" / "analyze_dialogue.py"
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class DialogueStudy(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(study.DATA.read_text(encoding="utf-8-sig"))

    def test_intervals_match_original_capture(self):
        s = study.analyze(self.data)
        first = json.loads(
            study.DATA.with_name("video_soundtrack.json").read_text(encoding="utf-8")
        )
        self.assertEqual(self.data["runs"]["record"]["intervals"], first["measurements"]["steps"])
        self.assertEqual(s["trials"]["record"]["mean_read_gib"], 28.59)
        self.assertEqual(s["trials"]["replay"]["mean_read_gib"], 15.51)
        self.assertIsNone(s["pairs"]["record-replay"]["exact_stream_ratio"])

    def test_both_streams_required(self):
        pair = "replay-packed"
        d = self.data["decoded"][pair]
        self.data["decoded"][pair] = {
            "rgb24": True,
            "pcm16": False,
            "rgb_bytes": d["rgb_bytes"],
            "pcm_bytes": d["pcm_bytes"],
        }
        self.assertIsNone(study.analyze(self.data)["pairs"][pair]["exact_stream_ratio"])
        self.data["decoded"][pair]["pcm16"] = True
        self.assertIsNotNone(study.analyze(self.data)["pairs"][pair]["exact_stream_ratio"])
        self.data["decoded"][pair]["mae"] = 0.01
        with self.assertRaises(ValueError):
            study.analyze(self.data)

    def test_missing_interval_or_bad_totals(self):
        for key, value in [
            ("verified_blocks", 999),
            ("packed_steps", 21),
            ("wall_s", float("nan")),
            ("intervals", []),
        ]:
            with self.subTest(key=key):
                run = self.data["runs"]["packed"]
                old = run[key]
                run[key] = value
                with self.assertRaises(ValueError):
                    study.analyze(self.data)
                run[key] = old

    def test_missing_window(self):
        self.data["longcat_windows"]["intervals"][0]["window"] = 0
        with self.assertRaises(ValueError):
            study.analyze(self.data)

    def test_incomplete_second_phase(self):
        self.data["runs"]["ltx"]["phases"].pop()
        with self.assertRaises(ValueError):
            study.analyze(self.data)

    def test_no_model_timing_as_cache_comparison(self):
        self.data["decoded"]["h3-ltx"] = self.data["decoded"]["record-replay"]
        with self.assertRaises(ValueError):
            study.analyze(self.data)
