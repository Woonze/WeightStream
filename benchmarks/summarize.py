"""Reproduce the published tables using only Python's standard library."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent


def collect(file, field):
    result = defaultdict(dict)
    with (ROOT / file).open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            series = result[row["profile"]]
            step = int(row["step"])
            if step in series:
                raise ValueError("Duplicate observation")
            series[step] = float(row[field])
    return result


def main():
    steps = collect("steps.csv", "seconds")
    print("Run             n   mean/s  median/s    min/s    max/s   2k/h")
    for name, series in steps.items():
        v = series.values()
        print(
            f"{name:14} {len(v):2} {mean(v):8.3f} {median(v):9.3f} {min(v):8.3f} {max(v):8.3f} {mean(v) * 2000 / 3600:6.2f}"
        )
    old, new = steps["production1"], steps["production2"]
    shared = sorted(old.keys() & new.keys())
    a, b = (mean(series[i] for i in shared) for series in (old, new))
    print(f"Matched steps {shared[0]}-{shared[-1]} | {a:.3f}s / {b:.3f}s = {a / b:.3f}x")
    with (ROOT / "loss.csv").open(newline="", encoding="utf8") as f:
        delta = max(
            abs(float(r["production1"]) - float(r["production2"])) for r in csv.DictReader(f)
        )
        print(f"Maximum absolute difference in running loss | {delta:.5g}")
    for field in ("process_read_mib", "drive_read_mib"):
        io = collect("io.csv", field)
        a, b = (mean(io[name].values()) for name in ("production1", "production2"))
        print(f"{field} per step | {a:.1f} -> {b:.1f} ({(1 - b / a) * 100:.2f}% decrease)")


if __name__ == "__main__":
    main()
