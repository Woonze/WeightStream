"""Regression checks for the four 50-step inference runs."""
import unittest

from benchmarks import analyze_inference as bench


class InferenceTrace(unittest.TestCase):
    def setUp(self):
        self.runs = bench.read_table(bench.ROOT / "inference_runs.csv", bench.RUN)
        self.steps = bench.read_table(bench.ROOT / "inference_steps.csv", bench.STEP)

    def test_trace(self):
        stats = bench.analyze(self.runs, self.steps)
        self.assertEqual(stats["baseline"]["resets"], 400)
        for key in ("queue", "full", "adaptive"):
            self.assertEqual(stats[key]["resets"], 0)

    def test_strength_trace(self):
        seconds = bench.audit_render(bench.ROOT / "strength_timing.csv", counters=False)
        self.assertEqual(seconds, 4163.546)

    def test_public_render_trace(self):
        seconds = bench.audit_render(bench.ROOT / "public_render.csv", counters=True)
        self.assertGreater(seconds, 0)

    def test_missing_step(self):
        with self.assertRaises(ValueError):
            bench.analyze(self.runs, self.steps[:-1])

    def test_supplementary_traces(self):
        extra = bench.extra()
        self.assertEqual(len(extra), 7)
        self.assertEqual(extra["scenes"], 2692.417)
        self.assertEqual(extra["resumed_large"], 1510.049)

    def test_mismatch(self):
        self.runs[1]["identical_png"] = "0"
        with self.assertRaises(ValueError):
            bench.analyze(self.runs, self.steps)

    def test_changed_memory(self):
        self.runs[2]["single_resident"] = "3"
        with self.assertRaises(ValueError):
            bench.analyze(self.runs, self.steps)

    def test_nan(self):
        self.steps[3]["seconds"] = "nan"
        with self.assertRaises(ValueError):
            bench.analyze(self.runs, self.steps)
