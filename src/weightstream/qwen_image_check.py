"""Compare two local Qwen-Image probes including every step and the saved pixels."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .qwen_image import difference


def read_trace(folder):
    trace = json.loads((folder / "trajectory.json").read_text(encoding="utf-8"))
    if not isinstance(trace.get("expected"), int) or trace["expected"] < 2:
        raise ValueError("Missing or invalid step count")
    steps = trace.get("steps")
    if not isinstance(steps, list) or len(steps) != trace["expected"]:
        raise ValueError("Incomplete trajectory")
    if trace.get("mode") in ("resident", "prefix16") and trace.get("pairs") != len(steps):
        raise ValueError("Incomplete CFG scheduling")
    digests = [trace.get("task"), trace.get("output")]
    for step in steps:
        digests.append(step.get("digest") if isinstance(step, dict) else None)
    if any(not isinstance(d, str) or not re.fullmatch("[a-f0-9]{64}", d) for d in digests):
        raise ValueError("Missing or invalid SHA-256 digest")
    return trace


def rgb(folder):
    from PIL import Image

    paths = list(folder.glob("*.png"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one PNG in {folder}")
    with Image.open(paths[0]) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.n_frames != 1:
            raise ValueError("Expected 8-bit RGB output")
        return image.size, image.tobytes()


def compare(left, right):
    left, right = Path(left).resolve(), Path(right).resolve()
    if left == right:
        raise ValueError("Use distinct output directories")
    first = difference(read_trace(left), read_trace(right))
    same = rgb(left) == rgb(right)
    return {"first_difference": first, "same_rgb": same, "exact": same and first is None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(args.control, args.candidate)
    print(json.dumps(result))
    if not result["exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
