import json
import runpy
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
analyze = runpy.run_path(str(BENCH / "analyze_voice.py"))["analyze"]


class VoiceReport(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((BENCH / "voice_runs.json").read_text("utf-8"))

    def test_reference(self):
        self.assertEqual(analyze(self.data)["matched_float32"], 2)

    def test_partial(self):
        self.data["trials"].pop()
        with self.assertRaises(ValueError):
            analyze(self.data)

    def test_parity(self):
        self.data["pairs"][1]["sameFloat32"] = False
        with self.assertRaises(ValueError):
            analyze(self.data)

    def test_clip(self):
        self.data["queue"][1]["master"]["peak"] = -0.5
        with self.assertRaises(ValueError):
            analyze(self.data)

    def test_missing_hit(self):
        self.data["trials"][2]["B"]["tts"]["cache"] = False
        with self.assertRaises(ValueError):
            analyze(self.data)
