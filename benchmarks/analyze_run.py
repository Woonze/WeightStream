"""Recompute the 2,000-update study with the standard library only."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

if __package__:
    from . import panel
else:
    import panel

ROOT = Path(__file__).parent
TRAIN_FIELDS = (
    "step seconds resolution peak_allocated_mib peak_reserved_mib average_loss "
    "raw_mib packed_mib io_wait_s host_wait_s submit_s prefetch_resets"
).split()
MIX = {"832x1248": 350, "912x1136": 1350, "1024x1024": 300}


def read_table(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"{path.name}: unexpected header")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("Malformed CSV row")
        return rows


def number(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"Bad measurement {value!r}")
    return x


def summarize(seconds):
    ordered = sorted(seconds)
    return dict(
        n=len(ordered),
        total=math.fsum(ordered),
        mean=mean(ordered),
        median=median(ordered),
        p95=ordered[math.ceil(0.95 * len(ordered)) - 1],
        maximum=ordered[-1],
    )


def training(rows):
    if Counter(r["resolution"] for r in rows) != MIX:
        raise ValueError("Training sample count or resolution mix changed")
    buckets = defaultdict(list)
    durations = []
    peak = reserved = 0
    for i, row in enumerate(rows, 1):
        if int(row["step"]) != i:
            raise ValueError("Missing or repeated optimizer update")
        number(row["average_loss"])
        a, b = int(row["peak_allocated_mib"]), int(row["peak_reserved_mib"])
        if not 0 < a <= b:
            raise ValueError("Invalid memory counters")
        peak, reserved = max(a, peak), max(b, reserved)
        if i == 1:
            if any(row[key] for key in ["seconds", *TRAIN_FIELDS[6:]]):
                raise ValueError("First update should have no preceding interval")
            continue
        for key in TRAIN_FIELDS[6:]:
            number(row[key])
        elapsed = number(row["seconds"])
        if not elapsed:
            raise ValueError("Empty interval")
        durations.append(elapsed)
        buckets[row["resolution"]].append(elapsed)
    return dict(
        all=summarize(durations),
        allocated=peak,
        reserved=reserved,
        buckets={key: summarize(values) for key, values in buckets.items()},
    )


def report(name, data):
    print(
        f"{name:10} {data['n']:4d}  {data['mean']:8.3f} {data['median']:8.3f}"
        f" {data['p95']:8.3f} {data['maximum']:8.3f} {data['total']:10.3f}"
    )


def main():
    stats = training(read_table(ROOT / "training_2000.csv", TRAIN_FIELDS))
    print("seconds       n      mean   median      p95      max      total")
    for key, values in sorted(stats["buckets"].items()):
        report(key, values)
    report("all", stats["all"])
    print(f"Peak MiB: {stats['allocated']} allocated / {stats['reserved']} reserved")
    timings = read_table(ROOT / "panel_timing.csv", panel.TIMING_FIELDS)
    panel.validate_timings(timings)
    outputs = read_table(ROOT / "panel_outputs.csv", panel.ROW_FIELDS)
    panel.validate_outputs(outputs)
    print(f"Images: {len(outputs)} across {len(panel.SCENES)} scenes")
    report("panel", summarize([float(r["seconds"]) for r in timings]))
    report("warm", summarize([float(r["seconds"]) for r in timings[1:]]))


if __name__ == "__main__":
    main()
