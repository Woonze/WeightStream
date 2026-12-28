"""Audit the Qwen4 measurements and optionally verify the source built for the trial."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

LEDGER = Path(__file__).with_name("qwen4_runs.json")
PAIRS = {"stock": ("base4",), "ws05": ("ws4", "ws4b"), "multi": ("multi4", "multi4b")}
EXTRA = {"canary", "q4verify", "director4", "storyboard4", "mtp4", "smoke"}
CASES = ("market", "studio", "qc")
TESTED = "ab6da0f5accfc32681176c91b6b48ca859dd13d42f22acdbe1911ce724c6c721"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_source(file):
    from weightstream.llama import patch

    result = patch(file.read_text(encoding="utf-8"), multi=True)
    require(hashlib.sha256(result.encode()).hexdigest() == TESTED, "Patched source mismatch")


def pool(rows):
    scenes = [r["outputs"][case] for r in rows for case in CASES[:2]]
    intervals = sum(s["out_tokens"] - 1 for s in scenes)
    elapsed = sum(s["decode_s"] for s in scenes)
    reads = sum(s["process_read_mib_per_token_est"] * (s["out_tokens"] - 1) for s in scenes)
    return {
        "decode": intervals / elapsed,
        "pair_seconds": sum(s["s"] for s in scenes) / len(rows),
        "read_mib": reads / intervals,
        "min_ram": min(r["ram_min"] for r in rows),
        "min_vram": min(r["vram_min"] for r in rows),
    }


def audit(rows):
    by_name = {r["run"]: r for r in rows}
    expected = EXTRA.union(*PAIRS.values())
    require(len(rows) == len(expected) and set(by_name) == expected, "Missing or duplicate run")
    require(sum(len(r["outputs"]) for r in rows) == 23, "Unexpected request count")
    base = by_name["base4"]
    for row in rows:
        run = row["run"]
        for key in ("cache", "multi", "ahead"):
            require(not row[key].get("errors"), f"{run} reported {key} mismatch")
        require(not row["multi"].get("fallbacks"), f"{run} reported I/O fallback")
        for case, rec in row["outputs"].items():
            for field in ("request", "response"):
                require(re.fullmatch("[0-9a-f]{64}", rec[field]), f"{run} invalid {field} digest")
            if case == "qc":
                require(rec["checks"]["exact_json_fields"], f"{run} JSON control failed")
            require(rec["decode_s"] > 0 and rec["out_tokens"] > 1, f"{run} invalid timing")
            rate = (rec["out_tokens"] - 1) / rec["decode_s"]
            require(math.isclose(rate, rec["tps"], rel_tol=1e-5), f"{run} inconsistent rate")
    for mode, names in PAIRS.items():
        for name in names:
            row = by_name[name]
            require(set(row["outputs"]) == set(CASES), f"{name} incomplete pair")
            require(row["mode"] == mode and row["lazy_ple"], f"{name} wrong mode")
            for key in ("model", "args", "seed"):
                require(row[key] == base[key], f"{name} changed {key}")
            require("WEIGHTSTREAM_CHECK" not in row["env"], "Verification contaminates timing")
            require(
                row["env"].get("WS_ASYNC") == {"stock": None, "ws05": "2", "multi": "3"}[mode],
                f"{name} wrong reader",
            )
            if mode != "stock":
                require(row["cache"].get("hits", 0) > 0, f"{name} cache inactive")
                key = "multi" if mode == "multi" else "ahead"
                require(row[key].get("used", 0) > 0, f"{name} reader inactive")
            if mode == "multi":
                require(row["multi"]["depth"] == 12, f"{name} wrong queue depth")
            for case, out in row["outputs"].items():
                require(
                    out["finish"] == "stop" and out["visible_chars"] > 0,
                    f"{name} incomplete {case}",
                )
                for key in (
                    "request",
                    "response",
                    "in_tokens",
                    "out_tokens",
                    "temperature",
                    "thinking",
                    "max_tokens",
                ):
                    require(out[key] == base["outputs"][case][key], f"{name} {case} changed {key}")
    for name in ("canary", "q4verify"):
        r = by_name[name]
        require(r["env"].get("WEIGHTSTREAM_CHECK") == "1", f"{name} missing checks")
        for key, field in (("multi", "used"), ("cache", "hits")):
            require(r[key]["checked"] == r[key][field] > 0, f"{name} incomplete {key} checks")
    return {mode: pool([by_name[n] for n in names]) for mode, names in PAIRS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Original b13735 src/llama-moe-cache.cpp")
    args = parser.parse_args()
    if args.source:
        verify_source(args.source)
        print("Patched C++ matches the tested Windows source (normalized LF).")
    rows = json.loads(LEDGER.read_text(encoding="utf8"))
    results = audit(rows)
    for mode, r in results.items():
        print(
            f"{mode:6s} {r['decode']:.3f} tok/s  {r['pair_seconds']:.2f} s/pair  "
            f"{r['read_mib']:.2f} MiB/tok  {r['decode'] / results['stock']['decode']:.3f}x stock  "
            f"{r['decode'] / results['ws05']['decode']:.3f}x v0.5"
        )
    for row in rows:
        if row["run"] in EXTRA:
            print(
                row["run"],
                {k: v["finish"] for k, v in row["outputs"].items()},
                "checked",
                row["cache"].get("checked", 0),
                row["multi"].get("checked", 0),
            )


if __name__ == "__main__":
    main()
