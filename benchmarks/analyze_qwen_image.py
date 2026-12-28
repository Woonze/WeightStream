"""Audit the recorded image workload without a GPU, weights, prompts or images."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, median


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def audit(data):
    require(data["version"] == 1, "Unknown format")
    f = data["flux2"]
    require(f["matrices"] == 112 and f["resets"] == 0 and f["repeated_png"] is True, "FLUX control")
    require(
        len(f["steps"]) == 50 and f["rows"] == 8 and all(map(positive, f["steps"])), "FLUX schedule"
    )
    require(sum(f["steps"]) < f["phases"]["render"], "FLUX step times")
    require(abs(sum(f["phases"].values()) - f["wall_s"]) < 0.1, "FLUX wall")
    runs = data["runs"]
    for name, run in runs.items():
        steps = run["steps"]
        require(len(steps) in (4, 40) and all(map(positive, steps)), name + " steps")
        require(run["refs"] in (1, 2), name + " references")
        require(sum(steps) <= run["generate_s"] + 0.01 <= run["seconds"] + 0.02, name + " wall")
        require(
            run["mode"] in ("stock", "resident", "native", "budget", "prefix16"), name + " mode"
        )
        require(
            run["forced_pairs"] == (len(steps) if run["mode"] in ("resident", "prefix16") else 0),
            name + " pairs",
        )
        require(run["prefix_caches"] == (2 if run["mode"] == "prefix16" else 0), name + " prefix")
        require(run["samples"] > 0 and run["max_gpu_mib"] > 0, name + " telemetry")
        require(0 <= run["pinned_mb"] <= 5861, name + " host residency")
    rows = {}
    for key, match in data["comparison"].items():
        a, b = (runs[name] for name in key.split("-"))
        bits = match["same_steps"]
        require(
            a["refs"] == b["refs"] and len(a["steps"]) == len(b["steps"]) == len(bits),
            key + " schedule",
        )
        require(
            all(type(bit) is bool for bit in [*bits, match["same_rgb"], match["same_output"]]),
            key + " flags",
        )
        first = next(
            (i for i, ok in enumerate(bits, 1) if not ok),
            None if match["same_output"] else "output",
        )
        require(first == match["first_difference"], key + " first mismatch")
        require(0 <= match["mean_abs_rgb"] <= match["max_abs_rgb"] <= 255, key + " RGB error")
        require(match["same_rgb"] == (match["max_abs_rgb"] == 0), key + " RGB equality")
        exact = first is None and match["same_rgb"]
        rows[key] = (exact, a["seconds"] / b["seconds"])
    for key in ("a0-a1", "b0-b1", "b2-b3", "c0-c2", "c0-c3", "c3-c2", "d0-d4"):
        require(rows[key][0], key + " expected matching trajectory")
    for key in ("a0-a2", "a0-d0", "b0-b2", "b1-b3", "c0-c1"):
        require(not rows[key][0], key + " lost recorded mismatch")
    for key in ("b2", "b3"):
        run = runs[key]
        require(run["budget_mib"] == 3584 and run["pinned_mb"] == 0, "One-reference policy")
        require(run["reported_preload"] == 2548.92, "One-reference preload")
    return rows


def audit_series(series, data):
    """Validate the per-image timings independently from the paired speed claims."""
    require(series["version"] == 1, "Unknown series format")
    require((series["width"], series["height"]) == (896, 1120), "Resolution")
    require(series["flux2_batch_s"] == data["flux2"]["wall_s"], "Batch timing")
    result = {"flux2_batch": series["flux2_batch_s"] / 8}

    def check(run, steps, refs, precision="int8"):
        require(run["steps"] == steps and run["refs"] == refs, "Job settings")
        require(run["precision"] == precision, "Weight format")
        require(run["compile"] in ("auto", "disabled"), "Compile mode")
        require(positive(run["seconds"]), "Job timing")
        require(run["sampled_gpu_mib"] > 0 and run["samples"] > 0, "Telemetry")
        if steps == 40:
            times = run["step_times"]
            require(len(times) == 40 and all(map(positive, times)), "Qwen schedule")
            require(sum(times) < run["seconds"], "Qwen step times")
            require(100 <= run["preload_mib"] <= 4096, "Qwen residency")
            require(0 <= run["pinned_mb"] <= 5861, "Host residency")
            require(positive(run["sampled_read_mib"]), "Reads")

    for model, steps in [("q", 40), ("f3", 50), ("k", 8)]:
        jobs = series[model]
        require(len(jobs) == 8, "Missing series member")
        for i, job in enumerate(jobs):
            check(job, steps, 1 if i < 2 else 2)
            if model == "q":
                link = {0: "b1", 4: "c2"}.get(i)
                require(job["compare"] == link, "Unverified pair")
                if link:
                    prior = data["runs"][link]
                    require(job["seconds"] == prior["seconds"], "Pair wall time")
                    require(job["step_times"] == prior["steps"], "Pair trajectory times")
                    require(job["pinned_mb"] == prior["pinned_mb"], "Pair host residency")
        result[model] = mean(job["seconds"] for job in jobs)
    extra = series["extras"]
    check(extra["q_prompt"], 40, 1)
    check(extra["k_prompt_and_ref"], 8, 1)
    check(extra["f3_int8"], 50, 1)
    check(extra["f3_bf16"], 50, 1, "bf16")
    for key in ("f3_bf16", "f3_int8"):
        run = extra[key]
        require(run["preload_mib"] == 3584 and run["compile"] == "disabled", "Precision test")
    for key in ("observer_non_latent", "jpg", "cuda_graph_bf16", "cuda_graph_int8"):
        require(positive(series["excluded"][key]), "Missing rejected test")
    return result


def main():
    data = json.loads(Path(__file__).with_name("qwen_image.json").read_text(encoding="utf-8"))
    rows = audit(data)
    for name, run in data["runs"].items():
        print(
            f"{name} {run['mode']:9s} {run['seconds']:8.3f}s  median after first {median(run['steps'][1:]):.3f}s"
        )
    for name, (ok, ratio) in rows.items():
        print(f"{name} {ratio:.3f}x" if ok else f"{name} mismatch, excluded")
    f = data["flux2"]
    print(f"FLUX control {f['rows']} images, {f['wall_s'] / f['rows']:.2f}s/image")
    series = json.loads(Path(__file__).with_name("photo_series.json").read_text(encoding="utf-8"))
    for name, seconds in audit_series(series, data).items():
        print(f"{name} mean {seconds:.2f}s/image")


if __name__ == "__main__":
    main()
