"""Replay the private-image-free BF16 inference traces using the standard library."""
from collections import defaultdict
from pathlib import Path
from statistics import median

if __package__:
    from .analyze_run import number, read_table
else:
    from analyze_run import number, read_table

ROOT = Path(__file__).parent
NAMES = ("baseline", "queue", "full", "adaptive")
RUN = ("trial start_ram_mib double_host single_host single_resident denoise_s wall_s "
       "max_latent_delta identical_png").split()
STEP = ("trial step seconds resets io_wait_s read_mib allocated_mib reserved_mib "
        "free_ram_mib").split()


def analyze(runs, steps):
    if [r["trial"] for r in runs] != list(NAMES):
        raise ValueError("Unexpected trials")
    groups = defaultdict(list)
    for row in steps:
        groups[row["trial"]].append(row)
    if set(groups) != set(NAMES):
        raise ValueError("Unexpected step groups")
    result = {}
    for trial in runs:
        name = trial["trial"]
        records = groups[name]
        if [int(s["step"]) for s in records] != list(range(1, 51)):
            raise ValueError("Incomplete or reordered trial")
        if number(trial["max_latent_delta"]) or trial["identical_png"] != "1":
            raise ValueError("Output mismatch")
        if name != "adaptive" and tuple(int(trial[k]) for k in RUN[2:5]) != (2, 12, 2):
            raise ValueError("Memory allocation changed in a matched pair")
        for r in records:
            for field in STEP[2:]:
                number(r[field])
            if not (0 < int(r["allocated_mib"]) <= int(r["reserved_mib"])):
                raise ValueError("Invalid memory figures")
            if not number(r["seconds"]) or not int(r["read_mib"]):
                raise ValueError("Missing measurements")
        denoise = number(trial["denoise_s"])
        wall = number(trial["wall_s"])
        if wall < denoise or abs(sum(float(r["seconds"]) for r in records) - denoise) > 0.026:
            raise ValueError("Inconsistent elapsed time")
        result[name] = dict(
            wall=wall,
            denoise=denoise,
            median=median(float(r["seconds"]) for r in records[1:]),
            resets=sum(int(r["resets"]) for r in records),
            read=median(int(r["read_mib"]) for r in records[1:]),
        )
    return result


def replay():
    return analyze(read_table(ROOT / "inference_runs.csv", RUN),
                   read_table(ROOT / "inference_steps.csv", STEP))


def extra():
    fields = STEP[:3] + ["cyclic"] + STEP[3:]
    rows = read_table(ROOT / "inference_extra.csv", fields)
    groups = defaultdict(list)
    for row in rows:
        for field in fields[1:]:
            number(row[field])
        if row["cyclic"] not in ("0", "1") or float(row["seconds"]) <= 0:
            raise ValueError("Invalid supplementary measurement")
        groups[row["trial"]].append(row)
    expected = {"prefetch", "style_sweep", "node_first", "node_updated", "resumed_large",
                "scenes", "heun_pair"}
    if set(groups) != expected:
        raise ValueError("Missing or unexpected supplementary trial")
    for records in groups.values():
        if [int(s["step"]) for s in records] != list(range(1, 51)):
            raise ValueError("Unexpected step sequence")
    return {key: round(sum(float(s["seconds"]) for s in records), 3)
            for key, records in groups.items()}


def audit_render(path, *, counters):
    fields = "step seconds allocated_mib reserved_mib free_ram_mib verified".split()
    if counters:
        fields.append("cumulative_resets")
    rows = read_table(path, fields)
    if [int(s["step"]) for s in rows] != list(range(1, 51)):
        raise ValueError("Invalid render sequence")
    resets = 0
    for row in rows:
        for field in fields:
            number(row[field])
        if int(row["verified"]) != 112 or float(row["seconds"]) <= 0:
            raise ValueError("Incomplete matrix audit or missing timing")
        if not 0 < int(row["allocated_mib"]) <= int(row["reserved_mib"]):
            raise ValueError("Invalid VRAM counters")
        if counters:
            value = int(row["cumulative_resets"])
            if value < resets:
                raise ValueError("Invalid cumulative reset count")
            resets = value
    return round(sum(float(row["seconds"]) for row in rows), 3)


if __name__ == "__main__":
    for key, stats in replay().items():
        print(key, stats)
    print("Other workloads, sum of step seconds", extra())
    print("Strength sweep, seconds", audit_render(ROOT / "strength_timing.csv", counters=False))
    print("Public runner, seconds", audit_render(ROOT / "public_render.csv", counters=True))
