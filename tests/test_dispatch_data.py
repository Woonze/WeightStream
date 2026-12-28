"""Check recorded aggregates and exercise the fail-closed paths on altered copies."""

import csv
import importlib.util
import json
from pathlib import Path
from unittest import TestCase

BASE = Path(__file__).resolve().parents[1] / "benchmarks"
spec = importlib.util.spec_from_file_location("analyze_dispatch", BASE / "analyze_dispatch.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class DispatchEvidenceTests(TestCase):
    def setUp(self):
        self.data = json.loads((BASE / "dispatch_runs.json").read_text(encoding="utf-8"))
        with (BASE / "dispatch_samples.csv").open(newline="", encoding="ascii") as f:
            self.samples = list(csv.DictReader(f))

    def test_recorded_samples(self):
        self.assertEqual(audit.check(self.data, self.samples), 11)

    def test_missing_sample(self):
        with self.assertRaises(ValueError):
            audit.check(self.data, self.samples[:-1])

    def test_inconsistent_distance(self):
        self.data["q_pairs"]["q0-q1"]["mae"] = -1
        with self.assertRaises(ValueError):
            audit.check(self.data, self.samples)

    def test_inconsistent_reported_rate(self):
        record = next(r for r in self.data["runs"] if r["engine"] == "text")
        record["tokens_s"] = record["tokens"] * 1000 / record["decode_ms"]
        with self.assertRaises(ValueError):
            audit.check(self.data, self.samples)

    def test_memory_out_of_range(self):
        self.samples[0]["free_vram_mib"] = self.data["device_mib"] + 1
        with self.assertRaises(ValueError):
            audit.check(self.data, self.samples)

    def test_failed_parameter_check(self):
        next(r for r in self.data["runs"] if r["engine"] == "f2")["graph_match"] = False
        with self.assertRaises(ValueError):
            audit.check(self.data, self.samples)

    def test_partial_clip(self):
        next(r for r in self.data["runs"] if r["engine"] == "lc")["frames"].pop()
        with self.assertRaises(ValueError):
            audit.check(self.data, self.samples)

    def test_wrong_pcm_length(self):
        next(r for r in self.data["runs"] if r["engine"] == "export")["samples_per_channel"] -= 1
        with self.assertRaises(ValueError):
            audit.check(self.data, self.samples)
