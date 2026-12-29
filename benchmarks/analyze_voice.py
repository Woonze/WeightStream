"""Replay the numerical checks for two ICL references and a matched speech control."""

import json
import math
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).with_name("voice_runs.json")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def synthesis(x):
    for k in ("rawSeconds", "inference_s", "prompt_s", "peakMiB", "promptBytes"):
        require(positive(x[k]), k)
    require(x["nativeHz"] == 24000 and x["reservedMiB"] >= x["peakMiB"], "format or peak")
    require(type(x["cache"]) is bool, "cache flag")
    return x


def analyze(data):
    require(data["schema"] == 1 and data["dtype"] == "bf16", "configuration")
    rows = data["trials"]
    require([r["case"] for r in rows] == list(range(1, 6)), "unpaired lines")
    summary = {}
    jobs = []
    for group in ("control", "A", "B"):
        takes = [row[group] for row in rows]
        for x in takes:
            require(positive(x["seconds"]), "duration")
            require(-60 <= x["lufs"] < 0 and -100 <= x["peak"] <= -1.9, "levels")
            for k in ("heldout", "within", "sound"):
                require(-1.00001 <= x[k] <= 1.00001, k)
            if group != "control":
                record = synthesis(x["tts"])
                require(abs(record["rawSeconds"] - x["seconds"]) < 0.011, "speech length")
                jobs.append(record)
        summary[group] = {
            k: round(mean(x[k] for x in takes), 5)
            for k in ("heldout", "within", "sound", "seconds")
        }
    require([r["group"] for r in data["pairs"]] == ["A", "B"], "cache pairs")
    for pair in data["pairs"]:
        require(pair["case"] == 1, "cache pair index")
        base = synthesis(pair["fresh"])
        hit = rows[0][pair["group"]]["tts"]
        require(not base["cache"] and hit["cache"], "cold / hit mismatch")
        require(base["promptBytes"] == hit["promptBytes"], "prompt changed")
        require(pair["sameFloat32"] is True, "audio mismatch")
        require(base["rawSeconds"] == hit["rawSeconds"], "duration mismatch")
    require(all(x["cache"] for x in jobs), "unexpected recompute")
    require(len(data["queue"]) == 2, "expected batch and single runs")
    for q in data["queue"]:
        require(positive(q["wall_s"]) and q["vram_delta"] >= 0, "queue metrics")
    single = data["queue"][1]
    require(synthesis(single["tts"])["cache"], "cross-process cache miss")
    m = single["master"]
    require((m["sample_rate"], m["channels"], m["codec"]) == (48000, 2, "pcm_s24le"), "master")
    require(m["peak"] <= -1.9 and m["duration"] >= single["tts"]["rawSeconds"], "headroom")
    fresh = median(r["fresh"]["prompt_s"] for r in data["pairs"])
    hit = median(rows[0][g]["tts"]["prompt_s"] for g in ("A", "B"))
    summary.update(
        matched_float32=2,
        median_prompt_s=round(fresh, 5),
        median_cached_s=round(hit, 5),
        median_inference_s=round(median(x["inference_s"] for x in jobs), 3),
        total_inference_s=round(sum(x["inference_s"] for x in jobs), 3),
        rtf=round(sum(x["inference_s"] for x in jobs) / sum(x["rawSeconds"] for x in jobs), 3),
        peak_mib=max(x["peakMiB"] for x in jobs),
        single_wall_s=single["wall_s"],
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(DATA.read_text("utf8"))), indent=2))
