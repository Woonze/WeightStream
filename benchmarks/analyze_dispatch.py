"""Check the anonymized studio dispatch measurements. Standard library only."""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).parent


def check(dataset, samples):
    if dataset["schema"] != 1 or dataset["overlap"] != 0:
        raise ValueError("Unexpected schema or overlapping workers")
    rows = dataset["runs"]
    if sorted(r["engine"] for r in rows) != [
        "export",
        "export",
        "f2",
        "f3",
        "h3",
        "k",
        "lc",
        "q",
        "q",
        "q",
        "text",
    ]:
        raise ValueError("Unexpected workload")
    if len(samples) != sum(r["samples"] for r in rows):
        raise ValueError("Unaccounted samples")
    for n, r in enumerate(rows):
        group = [s for s in samples if int(s["run"]) == n]
        if len(group) != r["samples"] or not group:
            raise ValueError("Missing or repeated sample group")
        times = [float(s["s"]) for s in group]
        if not (
            math.isfinite(r["wall_s"])
            and r["wall_s"] > 0
            and times == sorted(set(times))
            and 0 <= times[0] <= times[-1] <= r["wall_s"] + 0.01
        ):
            raise ValueError("Invalid timeline")
        if any(
            not 0 <= int(s["free_vram_mib"]) <= dataset["device_mib"]
            or not 0 <= int(s["free_ram_mib"]) <= dataset["host_mib"]
            or int(s["free_commit_mib"]) < 0
            for s in group
        ):
            raise ValueError("Capacity outside range")
        if not all(0 <= int(s["gpu_pct"]) <= 100 for s in group):
            raise ValueError("Invalid device utilization")
        if dataset["device_mib"] - min(int(s["free_vram_mib"]) for s in group) != r["peak_gpu_mib"]:
            raise ValueError("Peak VRAM mismatch")
        if min(int(s["free_ram_mib"]) for s in group) != r["min_ram_mib"]:
            raise ValueError("Host headroom mismatch")
        if min(int(s["free_commit_mib"]) for s in group) != r["min_commit_mib"]:
            raise ValueError("Commit headroom mismatch")
        k = r["engine"]
        if k in ("q", "k", "f3", "h3", "lc") and not r["task_match"]:
            raise ValueError("Non-matching job parameters")
        if k == "text" and (
            not r["stop"]
            or r["tokens"] < 2
            or r["decode_ms"] <= 0
            # This server reports n predictions and times n-1 decode intervals.
            or not math.isclose(
                (r["tokens"] - 1) * 1000 / r["decode_ms"], r["tokens_s"], abs_tol=0.00005
            )
        ):
            raise ValueError("Incomplete text or invalid rate")
        if k in ("q", "k", "f2", "f3"):
            if [r["width"], r["height"]] != [896, 1120]:
                raise ValueError("Unexpected still frame dimensions")
            if r["steps"] != {"q": 40, "k": 8, "f2": 50, "f3": 50}[k]:
                raise ValueError("Changed schedule")
        if k == "f2" and not all(
            (r["prompt_link"], r["graph_match"], r["history_ok"], r["step_count"] == 50)
        ):
            raise ValueError("Lost prompt, node, or step")
        if k == "q" and r["verified_steps"] != 40:
            raise ValueError("Incomplete image trajectory")
        if k == "q" and (
            (r["first_difference"] is None and not r["rgb_match"])
            or r["first_difference"] not in (None, "output", *range(1, 41))
        ):
            raise ValueError("Inconsistent image comparison")
        if k == "h3" and not (
            r["verified_steps"] == r["steps"] == 20
            and r["frames"] == [294]
            and r["staged"] == 20
            and r["conditioning_hit"]
        ):
            raise ValueError("Incomplete replay")
        if k == "lc" and r["frames"] != [93, 173, 253, 309]:
            raise ValueError("Incomplete final video")
        if k == "export" and not (
            r["verified_video"] and r["verified_pcm"] and r["samples_per_channel"] > 0
        ):
            raise ValueError("Failed remux verification")
    if sorted(
        (r["shift_ms"], r["samples_per_channel"]) for r in rows if r["engine"] == "export"
    ) != [(0, 588000), (80, 593280)]:
        raise ValueError("Incorrect edit landmarks")
    images = [r for r in rows if r["engine"] == "q"]
    if not dataset["same_q_config"]:
        raise ValueError("Non-matching Qwen-Image configuration")
    if [r["mode"] for r in images] != ["resident", "native", "resident"]:
        raise ValueError("Unexpected Qwen-Image comparison order")
    pairs = dataset["q_pairs"]
    if len(pairs) != 12:
        raise ValueError("Incomplete comparison matrix")
    for i, job in enumerate(images):
        target = "q" + str(i)
        for label in ["b0", "b2", "b3"] + ["q" + str(j) for j in range(i)]:
            pair = pairs[label + "-" + target]
            if not 0 <= pair["mae"] <= 255 or pair["rgb_match"] != (pair["mae"] == 0):
                raise ValueError("Inconsistent pixel distance")
            if pair["first_difference"] not in (None, "output", *range(1, 41)):
                raise ValueError("Invalid first difference")
            if label == "b0" and any(pair[k] != job[k] for k in ("rgb_match", "first_difference")):
                raise ValueError("Inconsistent stock comparison")
    return len(rows)


def main():
    dataset = json.loads((HERE / "dispatch_runs.json").read_text(encoding="utf-8"))
    with (HERE / "dispatch_samples.csv").open(newline="", encoding="ascii") as f:
        samples = list(csv.DictReader(f))
    count = check(dataset, samples)
    print(f"Verified {count} jobs and {len(samples)} samples")
    for row in dataset["runs"]:
        desc = f"{row['engine']:7} {row['wall_s']:9.3f}s | {row['peak_gpu_mib']:4} MiB"
        if "baseline_s" in row:
            if (
                row["rgb_match"]
                and row.get("pcm_match", True)
                and row.get("first_difference") is None
            ):
                desc += f" | historical ratio {row['baseline_s'] / row['wall_s']:.3f}x"
            desc += f" | RGB match: {row['rgb_match']}"
        print(desc)
    images = [r for r in dataset["runs"] if r["engine"] == "q"]
    for pair, i in [("q0-q1", 0), ("q1-q2", 2)]:
        record = dataset["q_pairs"][pair]
        if record["rgb_match"] and record["first_difference"] is None:
            print(
                f"{pair} matched stock / resident {images[1]['wall_s'] / images[i]['wall_s']:.3f}x"
            )
        else:
            print(f"{pair} excluded, first difference {record['first_difference']}")


if __name__ == "__main__":
    main()
