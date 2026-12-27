"""Check matched runs and recalculate weighted decode rates from both public ledgers."""

import json
from pathlib import Path
from analyze_moe import summary

ROOT = Path(__file__).parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def audit(rows):
    for row in rows:
        meta = row.get("server_cumulative", {})
        if meta.get("mismatch") or meta.get("io_fallback") or meta.get("AHEAD", {}).get("errors"):
            raise ValueError(f"IO or cache failure in {row['trial']}")
        if row.get("ws_last_sample_cumulative", {}).get("errors"):
            raise ValueError(f"Host verification failure in {row['trial']}")
    rates = {}
    for trial in ("ref2", "full4", "pbase", "pnopre", "pgrow", "pgrepeat"):
        rates[trial] = summary(rows, trial)
    return rates


def main():
    old = read("moe_runs.json")
    new = read("forecast_runs.json")
    rates = audit(old + new)
    for name, (rate, io, wall) in rates.items():
        print(
            f"{name:10} {rate:.3f} tok/s  {rate / rates['ref2'][0]:.3f}x stock  "
            f"{rate / rates['full4'][0]:.3f}x v0.4  {io:.1f} MiB/tok  {wall:.2f} s"
        )
    fast = [r for r in new if r["trial"] in ("pgrow", "pgrepeat") and r["case"] != "qc"]
    combined = sum(r["tokens"] - 1 for r in fast) / sum(r["decoded_s"] for r in fast)
    print(f"Pooled decode {combined:.3f} tok/s, {combined / rates['ref2'][0]:.3f}x stock")
    for row in new:
        if row.get("server_cumulative", {}).get("AHEAD", {}).get("issued"):
            print(row["trial"], row["server_cumulative"]["AHEAD"])


if __name__ == "__main__":
    main()
