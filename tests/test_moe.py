import importlib.util
import json
import unittest
from pathlib import Path

from weightstream.llama import NATIVE, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("report", ROOT / "benchmarks/analyze_moe.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class TestMoE(unittest.TestCase):
    def test_adapter(self):
        for file in ("ws_moe.hpp", "ws_demote.inc", "llama-LICENSE.txt"):
            self.assertTrue((NATIVE / file).read_bytes())
        with self.assertRaises(ValueError):
            patch("struct moe_cache_reader {};\n")

    def test_ledger(self):
        rows = json.loads((ROOT / "benchmarks/moe_runs.json").read_text(encoding="utf8"))
        self.assertEqual(len({r["trial"] for r in rows}), 25)
        self.assertEqual(sum(r["stop"] == "incomplete" for r in rows), 2)
        self.assertAlmostEqual(report.summary(rows, "full4")[0], 5.51746, places=4)
        self.assertAlmostEqual(report.summary(rows, "ref2")[0], 2.97319, places=4)
        report.group(rows, "full4")["market"]["output_sha256"] = None
        with self.assertRaises(ValueError):
            report.summary(rows, "full4")
