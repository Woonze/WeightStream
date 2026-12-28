import importlib.util
import json
from pathlib import Path
import unittest

from weightstream.llama import NATIVE, _add_multi, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qwen4_report", ROOT / "benchmarks/analyze_qwen4.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class TestQwen4(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(report.LEDGER.read_text(encoding="utf8"))
        self.runs = {r["run"]: r for r in self.rows}

    def test_pooled_timings(self):
        results = report.audit(self.rows)
        for key, rate in (("stock", 3.55728), ("ws05", 10.0286), ("multi", 10.34148)):
            self.assertAlmostEqual(results[key]["decode"], rate, places=3)
        self.assertAlmostEqual(results["multi"]["pair_seconds"], 315.272, places=3)
        self.assertEqual(self.runs["q4verify"]["multi"]["checked"], 13845)
        self.assertEqual(self.runs["q4verify"]["cache"]["checked"], 12516)

    def test_reject_modified_inputs_outputs_and_truncation(self):
        rec = self.runs["multi4"]["outputs"]["studio"]
        for key, bad in (
            ("finish", "length"),
            ("request", "a" * 64),
            ("response", "a" * 64),
            ("out_tokens", 1),
            ("decode_s", 0),
        ):
            with self.subTest(key=key):
                old = rec[key]
                rec[key] = bad
                with self.assertRaises(ValueError):
                    report.audit(self.rows)
                rec[key] = old

    def test_reject_bad_verification(self):
        for key in ("cache", "multi"):
            rec = self.runs["q4verify"][key]
            rec["errors"] = 1
            with self.assertRaises(ValueError):
                report.audit(self.rows)
            rec["errors"] = 0
            rec["checked"] -= 1
            with self.assertRaises(ValueError):
                report.audit(self.rows)
            rec["checked"] += 1

    def test_reject_duplicate_and_wrong_profile(self):
        with self.assertRaises(ValueError):
            report.audit(self.rows + [self.rows[0]])
        self.runs["ws4"]["env"]["WEIGHTSTREAM_CHECK"] = "1"
        with self.assertRaises(ValueError):
            report.audit(self.rows)

    def test_exclude_non_matched_runs(self):
        before = report.audit(self.rows)
        self.runs["director4"]["outputs"]["market"]["s"] = 1e6
        self.runs["storyboard4"]["outputs"]["market_revised"]["s"] = 1e6
        self.assertEqual(before, report.audit(self.rows))

    def test_source_guard_and_packaging(self):
        with self.assertRaisesRegex(ValueError, "b13735"):
            patch("already patched", multi=True)
        batch = (NATIVE / "ws_batch.inc").read_text(encoding="utf8")
        edits = {}
        _add_multi(edits.__setitem__, batch)
        self.assertEqual(len(edits), 6)
        combined = "\n".join(edits.values())
        for marker in [
            "#ifdef _WIN32",
            "WS_DEPTH",
            "GetOverlappedResult",
            "submit_multi",
            "take_multi",
            "finish_multi",
            "report_multi",
            "n_tokens==1",
        ]:
            self.assertIn(marker, combined)
