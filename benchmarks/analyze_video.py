"""Recompute the H3 measurements from counters only, using the Python standard library."""

import csv
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / f"video_{name}.csv").open(encoding="ascii", newline="") as file:
        return list(csv.DictReader(file))


def analyze(runs, steps):
    summary = {}
    if len(runs) != 16 or {r["id"] for r in steps} != {r["id"] for r in runs}:
        raise ValueError("Missing or orphaned trials")
    for run in runs:
        i = int(run["id"])
        if i in summary:
            raise ValueError("Duplicate run")
        pairs = [p for p in steps if int(p["id"]) == i]
        if len(pairs) not in (18, 19) or [int(p["step"]) for p in pairs] != list(
            range(2, 2 + len(pairs))
        ):
            raise ValueError("Invalid sampled intervals")
        seconds = [float(p["seconds"]) for p in pairs]
        reads = [float(p["read_gib"]) for p in pairs]
        wall = float(run["wall_s"])
        if (
            not all(math.isfinite(x) and x > 0 for x in [*seconds, *reads, wall])
            or sum(seconds) >= wall
        ):
            raise ValueError("Invalid measurement")
        summary[i] = {
            "scene": run["scene"],
            "mode": run["mode"],
            "wall": wall,
            "dimensions": (int(run["width"]), int(run["height"]), int(run["frames"])),
            "mean": statistics.mean(seconds),
            "median": statistics.median(seconds),
            "reads": statistics.mean(reads),
        }
    if sorted(summary) != list(range(1, 17)):
        raise ValueError("Unexpected trial ID")
    for a, b in [(1, 2), (2, 3), (9, 10), (2, 14), (14, 15), (2, 15)]:
        for field in ("scene", "dimensions"):
            if summary[a][field] != summary[b][field]:
                raise ValueError("Mismatched control")
    return summary


def main():
    report = analyze(read("runs"), read("steps"))
    print("trial   scene       mode      wall_s   step_s   p50_s   GiB/step")
    for i, r in report.items():
        print(
            f"{i:5}   {r['scene']:10}  {r['mode']:8} {r['wall']:8.2f} {r['mean']:8.2f} {r['median']:7.2f} {r['reads']:10.2f}"
        )
    for a, b in [(1, 2), (2, 3), (9, 10), (2, 14), (14, 15), (2, 15)]:
        left, right = report[a], report[b]
        print(
            f"Trial {a} to {b}: wall ratio {left['wall'] / right['wall']:.3f}x, "
            f"step ratio {left['mean'] / right['mean']:.3f}x, "
            f"read reduction {100 * (1 - right['reads'] / left['reads']):.1f}%"
        )


if __name__ == "__main__":
    main()
