"""Recompute the dialogue comparison from anonymized counters, with a strict parity gate."""

import json
import math
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).with_name("video_dialogue.json")
REPEATS = ("record", "replay", "packed")
SCENES = ("h3", "longcat", "ltx", "anchor", "motion", "preload")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def window_cost(windows, run):
    costs = []
    for window in range(1, 5):
        samples = [v for v in windows["intervals"] if v["window"] == window]
        steps = [v["step"] for v in samples]
        check(steps in (list(range(2, 8)), list(range(2, 9))), "Incomplete window")
        for sample in samples:
            check(positive(sample["seconds"]) and positive(sample["read_gib"]), "Invalid cost")
        costs.extend(v["seconds"] for v in samples)
    check(len(costs) == len(windows["intervals"]), "Unknown window")
    check(sum(costs) < run["wall_s"], "Intervals exceed wall time")
    check([v["frame"] for v in windows["transitions"]] == [93, 173, 253], "Changed seams")
    return round(median(costs), 2)


def analyze(data):
    runs = data["runs"]
    check(set(runs) == set(REPEATS + SCENES), "Expected three controls and six scene trials")
    results = {}
    for key, r in runs.items():
        check(
            all(
                positive(r[k])
                for k in ("wall_s", "width", "height", "frames", "fps", "read_gib", "peak_gpu_mib")
            ),
            "Bad measurement",
        )
        check(0 <= r["max_frame"] < r["frames"], "Invalid frame")
        summary = {"seconds": r["wall_s"], "duration_s": round(r["frames"] / r["fps"], 3)}
        if key in REPEATS or key == "h3":
            check(
                (r["width"], r["height"], r["frames"], r["fps"]) == (704, 896, 294, 24),
                "Changed H3 geometry",
            )
            check(r["mode"] == ("record" if key == "record" else "replay"), "Wrong mode")
            check(
                r["conditioning_hit"] is (key in ("replay", "packed")),
                "Unexpected conditioning key",
            )
            check(r["verified_blocks"] == 1000, "Incomplete traversal")
            check(
                0 <= r["packed_steps"] <= 20 if key == "packed" else r["packed_steps"] == 0,
                "Wrong staging count",
            )
            intervals = r["intervals"]
            check(
                len(intervals) in (18, 19)
                and [i["step"] for i in intervals] == list(range(2, 2 + len(intervals))),
                "Invalid intervals",
            )
            reads = [i["read_gib"] for i in intervals]
            times = [i["seconds"] for i in intervals]
            check(all(map(positive, reads + times)) and sum(times) < r["wall_s"], "Invalid samples")
            summary.update(
                median_s=round(median(times), 2),
                mean_read_gib=round(mean(reads), 2),
                uploads=1000 - 49 * r["packed_steps"] if key != "record" else None,
            )
        if key in SCENES:
            check(
                0 <= r["detected"] <= r["frames"] and 0 <= r["faces"] <= r["frames"],
                "Invalid face counts",
            )
            for metric in ("start_med", "refs_med", "audio_corr", "mouth_voice_r"):
                check(r[metric] is None or -1 <= r[metric] <= 1, "Invalid similarity")
            check(
                len(r["closure_minima"]) == 3
                and all(math.isfinite(x) and x >= 0 for x in r["closure_minima"]),
                "Incomplete speech windows",
            )
            summary.update(max_transition_s=round(r["max_frame"] / r["fps"], 3))
        results[key] = summary
    for key in ("longcat", "anchor"):
        results[key]["median_s"] = window_cost(data[key + "_windows"], runs[key])
    for key in ("ltx", "motion", "preload"):
        samples = runs[key]["phases"]
        expected = [(1, i) for i in range(2, 8)] + [(2, 2)]
        check([(s["phase"], s["step"]) for s in samples] == expected, "Missing phase")
        for sample in samples:
            check(positive(sample["seconds"]) and positive(sample["read_gib"]), "Invalid cost")
        check(sum(s["seconds"] for s in samples) < runs[key]["wall_s"], "Invalid LTX time")
        results[key]["phase_one_median_s"] = median(
            s["seconds"] for s in samples if s["phase"] == 1
        )
    audits = data["cpu_audits"]
    check(
        len(audits) == 2
        and all(a["packed_steps"] == 20 and a["projection_calls"] == 1000 for a in audits),
        "Incomplete CPU audits",
    )
    pairs = {f"{a}-{b}" for i, a in enumerate(REPEATS) for b in REPEATS[i + 1 :]}
    pairs.add("ltx-preload")
    check(set(data["decoded"]) == pairs, "Wrong controls")
    effects = {}
    for pair, d in data["decoded"].items():
        a, b = pair.split("-")
        check(type(d["rgb24"]) is bool and type(d["pcm16"]) is bool, "Missing comparison")
        for field in ("width", "height", "fps", "frames"):
            check(runs[a][field] == runs[b][field], "Changed output format")
        frames = runs[a]["frames"]
        size = frames * runs[a]["width"] * runs[a]["height"] * 3
        check(d["rgb_bytes"] == size and positive(d["pcm_bytes"]), "Invalid stream sizes")
        if not d["rgb24"]:
            check(
                0 < d["frames_unequal"] <= frames
                and 0 <= d["first"] <= d["worst"] < frames
                and 0 < d["mae"] <= d["peak"] <= 255
                and 0 < d["pc"] <= 100
                and positive(d["psnr"]),
                "Invalid pixel difference",
            )
        else:
            check(not d.get("frames_unequal", 0) and not d.get("mae", 0), "Contradictory parity")
        ratio = round(runs[a]["wall_s"] / runs[b]["wall_s"], 4)
        effects[pair] = {
            "time_ratio": ratio,
            "exact_stream_ratio": ratio if d["rgb24"] and d["pcm16"] else None,
        }
    return {"trials": results, "pairs": effects}


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(DATA.read_text(encoding="utf-8-sig"))), indent=2))
