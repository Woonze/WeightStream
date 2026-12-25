"""Reproduce the two-epoch diagnosis from anonymized timings. No models or GPU."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent
THRESHOLD = 40


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def main():
    timings = read("shape_trace.csv")
    seconds = {int(r["step"]): float(r["seconds"]) for r in timings}
    if list(seconds) != list(range(2, 161)):
        raise ValueError("Missing or repeated steps")
    for row in read("steps.csv"):
        if row["profile"] == "production2" and seconds[int(row["step"])] != float(row["seconds"]):
            raise ValueError("Pilot timings disagree")
    epochs = [[t for i, t in seconds.items() if (i - 1) // 80 == epoch] for epoch in range(2)]
    for i, times in enumerate(epochs, 1):
        print(
            f"Epoch {i} | n={len(times)} | mean {mean(times):.3f}s | median {median(times):.3f}s | {sum(t > THRESHOLD for t in times)} slow"
        )
    fast = [t for t in seconds.values() if t <= THRESHOLD]
    slow = [t for t in seconds.values() if t > THRESHOLD]
    print(f"Fast {len(fast)} x {mean(fast):.3f}s | slow {len(slow)} x {mean(slow):.3f}s")
    print(f"Slow share {100 * sum(slow) / sum(seconds.values()):.2f}% of elapsed step time")
    print(
        f"Observed {mean(seconds.values()):.3f}s/step | linear {2000 * mean(seconds.values()) / 3600:.2f}h"
    )
    groups = defaultdict(list)
    for r in timings:
        if r["inferred_bucket"]:
            groups[r["inferred_bucket"]].append(float(r["seconds"]))
    for label, times in sorted(groups.items()):
        print(
            f"{label:10} | n={len(times):2} | mean {mean(times):.3f}s | slow {sum(t > THRESHOLD for t in times)}"
        )
    for n in (4, 8, 12, 16, 24):
        windows = [ts[j : j + n] for ts in epochs for j in range(len(ts) - n + 1)]
        missed = sum(max(window) <= THRESHOLD for window in windows)
        print(
            f"Natural {n:2} steps | {missed}/{len(windows)} windows miss all slow steps ({100 * missed / len(windows):.1f}%)"
        )
    for factor in (0.25, 0.50, 1.0):
        recovered = (mean(slow) - mean(fast)) * len(slow) * factor / len(seconds)
        print(
            f"Scenario {100 * factor:.0f}% of gap recovered | {mean(seconds.values()) - recovered:.3f}s/step | {2000 * recovered / 3600:.2f}h saved per 2000"
        )
    io = read("intervals.csv")
    for start, end in [(2, 9), (10, 10)]:
        group = [r for r in io if start <= int(r["step"]) <= end]
        low = (
            sum(
                int(r["interval_ms"])
                for r in group
                if int(r["process_read_mib"]) * 1000 < 160 * int(r["interval_ms"])
            )
            / 1000
        )
        print(
            f"Steps {start}-{end} | below 160 MiB/s for {low / (end - start + 1):.2f}s per step | {sum(int(r['process_read_mib']) for r in group) / (end - start + 1):.1f} MiB per step"
        )


if __name__ == "__main__":
    main()
