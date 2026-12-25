"""Analyze archived measurements and model block traffic without a GPU or weights."""

import csv
from pathlib import Path
from statistics import mean

from weightstream.locality import LEGACY, disk_visits, estimate, priorities
from weightstream.planner import Profile

ROOT = Path(__file__).parent


def analyze(threshold=160):
    with (ROOT / "intervals.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "io.csv").open(newline="") as f:
        expected = {
            int(r["step"]): int(r["process_read_mib"])
            for r in csv.DictReader(f)
            if r["profile"] == "production2"
        }
    for step, amount in expected.items():
        if sum(int(r["process_read_mib"]) for r in rows if int(r["step"]) == step) != amount:
            raise ValueError("Counter data do not agree")
    groups = [[], []]
    for row in rows:
        active = int(row["process_read_mib"]) * 1000 >= threshold * int(row["interval_ms"])
        groups[active].append(row)
    for name, g in zip(("lower", "higher"), groups):
        print(
            f"{threshold:3} MiB/s {name:6} | n={len(g):3} | GPU {mean(float(r['gpu_pct']) for r in g):5.2f}% | CPU {mean(float(r['cpu_pct']) for r in g):5.2f}%"
        )


def main():
    for threshold in (80, 160, 320):
        analyze(threshold)
    p = Profile("balanced", 2, 3, 19, 16, 4, True)
    targets = priorities([p])
    print("Predicted cold block visits", sum(disk_visits(p).values()))
    print("Redundant legacy entries", sorted(set(LEGACY) - set(targets)))
    print("Missing legacy entries", sorted(set(targets) - set(LEGACY)))
    # Aggregate ratios from the prototype's historical file size and in-RAM counters.
    legacy_ratio = 4256374784 / 5408 / 2**20
    dense_ratio = 7337 / 10400
    old = estimate(p, legacy_ratio, LEGACY)
    for kind, ratio, keys in (
        ("legacy", legacy_ratio, LEGACY),
        ("reordered", legacy_ratio, targets),
        ("adaptive", dense_ratio, targets),
    ):
        io = estimate(p, ratio, keys)
        footprint = sum(832 if k[0] == "double" else 416 for k in keys) * ratio
        print(
            f"{kind:10} {footprint:7.1f} MiB file | {io:7.1f} MiB/step | {100 * (1 - io / old):5.2f}% fewer modeled bytes"
        )


if __name__ == "__main__":
    main()
