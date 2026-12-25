"""Recompute the weighted timings from the sanitized CUDA coverage trials."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(path):
    runs = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            runs[row["run"]].append(row)
    groups = defaultdict(list)
    for name, rows in runs.items():
        labels = ["1024x1024", "832x1248", "912x1136"]
        if [r["resolution"] for r in rows] != labels * (2 if name == "combined" else 1):
            raise ValueError(f"{name} coverage mismatch")
        if [int(r["batches"]) for r in rows] != [12, 14, 54] * (len(rows) // 3):
            raise ValueError(f"{name} dataset mix changed")
        seconds = sum(float(r["seconds"]) * int(r["batches"]) for r in rows)
        weighted = seconds / sum(int(r["batches"]) for r in rows)
        groups[name.rstrip("12")].append(weighted)
        requested = mean(float(r["source_mib"]) + float(r["cache_mib"]) for r in rows)
        reserved = max(int(r["reserved_mib"]) for r in rows)
        print(
            f"{name:10s} {weighted:6.3f} s/step  {requested:7.1f} MiB read  {reserved} MiB reserved"
        )
    baseline = mean(groups["legacy"])
    for k, values in groups.items():
        t = mean(values)
        print(
            f"{k:10s} {t:6.3f} s/step  {100 * (t / baseline - 1):+6.2f}% time vs legacy  {t / 2:.2f} h/1800 steps"
        )


if __name__ == "__main__":
    summarize(Path(__file__).with_name("cuda.csv"))
