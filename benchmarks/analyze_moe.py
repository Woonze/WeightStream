"""Validate and summarize the public ledger, including incomplete jobs."""
from pathlib import Path
import json

CASES = ("market", "studio")


def group(rows, name):
    runs = {r["case"]: r for r in rows if r["trial"] == name and r["stop"] == "stop"}
    if not all(case in runs for case in (*CASES, "qc")) or not runs["qc"]["qc"]:
        raise ValueError(f"Missing completed job or invalid QC for {name}")
    return runs


def summary(rows, name):
    base = group(rows, "ref2")
    results = group(rows, name)
    for case, ref in base.items():
        for key in ("seed", "prompt_sha256", "tokens", "max_tokens", "input", "output_sha256"):
            if not ref[key] or ref[key] != results[case][key]:
                raise ValueError(f"Mismatch in {name} {case} {key}")
    runs = [results[c] for c in CASES]
    intervals = sum(r["tokens"] - 1 for r in runs)
    rate = intervals / sum(r["decoded_s"] for r in runs)
    read = sum(r["process_read_mib_per_token_est"] * (r["tokens"] - 1) for r in runs)
    return rate, read / intervals, sum(r["wall_s"] for r in runs)


def main():
    rows = json.loads(Path(__file__).with_name("moe_runs.json").read_text(encoding="utf-8"))
    baseline = summary(rows, "ref2")[0]
    for name in ("ref2", "full4", "reuse2"):
        rate, read, wall = summary(rows, name)
        print(f"{name:8} {rate:.3f} tok/s  {rate/baseline:.3f}x  {read:.1f} MiB/tok  {wall:.2f} s")
    checks = 0
    for row in rows:
        if row["stop"] == "incomplete":
            print("Startup failed, excluded:", row["trial"])
        sample = row.get("ws_last_sample_cumulative", {})
        if sample.get("errors") or row.get("ws_mismatches"):
            raise ValueError(f"Invalid RAM hit in {row['trial']}")
        checks += sample.get("checked", 0)
    print(len({r['trial'] for r in rows}), "launches,", checks, "sampled byte comparisons")


if __name__ == "__main__":
    main()
