from pathlib import Path
import contextlib
import importlib.util
import io
import json
import sys
import unittest
from unittest.mock import patch

from weightstream.llama import NATIVE, patch as adapt

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("moe_client", ROOT / "benchmarks/run_moe.py")
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class TestForecast(unittest.TestCase):
    def test_route_replay_starts_without_history(self):
        plugin = importlib.util.spec_from_file_location(
            "routes", ROOT / "benchmarks/replay_routes.py"
        )
        routes = importlib.util.module_from_spec(plugin)
        plugin.loader.exec_module(routes)
        samples = [(i, 0, tuple(range(8)), [0], []) for i in range(100)]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            routes.sim(samples, {0: 1.0}, 4096, "fifo", True)
        self.assertIn("lag frozenset 4 matches/pred/hit 4 4 4", output.getvalue())

    def test_reject_modified(self):
        for file in ("ws_forecast.hpp", "ws_planner.inc", "ws_trim.inc", "ws_ahead.inc"):
            self.assertTrue((NATIVE / file).read_bytes())
        with self.assertRaises(ValueError):
            adapt("struct moe_cache_reader {};\n", forecast=True)

    def test_local_client(self):
        for stop in ["stop", "length"]:
            blocks = [
                {"choices": [{"delta": {"reasoning_content": "private scratch"}}]},
                {"choices": [{"delta": {"content": "private content"}}]},
                {
                    "choices": [{"delta": {}, "finish_reason": stop}],
                    "timings": {
                        "prompt_n": 12,
                        "predicted_n": 8,
                        "predicted_ms": 2000,
                        "predicted_per_second": 3.5,
                    },
                },
            ]
            raw = b"".join(b"data: " + json.dumps(b).encode() + b"\n\n" for b in blocks)
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["run_moe.py", __file__]),
                patch.object(client.urllib.request, "build_opener") as opener,
                contextlib.redirect_stdout(stdout),
            ):
                opener.return_value.open.return_value = io.BytesIO(raw + b"data: [DONE]\n")
                if stop == "stop":
                    client.main()
                else:
                    with self.assertRaises(SystemExit):
                        client.main()
                req = opener.return_value.open.call_args[0][0]
                self.assertEqual(req.full_url, "http://127.0.0.1:19365/v1/chat/completions")
                self.assertNotIn("private", stdout.getvalue())
                self.assertEqual(json.loads(stdout.getvalue())["tps"], 3.5)
