"""Validation shared between the optional CUDA study and CPU replay."""

import math
import re
from collections import Counter
from itertools import product

STEPS = (800, 1200, 1600, 2000)
SCENES = {"portrait": 16821, "street": 50217, "evening": 73409}
SIZE = (896, 1120)
N = 50
GUIDANCE = 4.0
MODULES = 112
ROW_FIELDS = ["scene", "seed", "step", "width", "height", "rgb_sd", "order"]
TIMING_FIELDS = ["iteration", "seconds", "peak_allocated_mib", "peak_reserved_mib", "verified"]


def validate_cases(cases, *, allow_single=False):
    sizes = (1, len(SCENES)) if allow_single else (len(SCENES),)
    if not isinstance(cases, list) or len(cases) not in sizes:
        raise ValueError("Unexpected number of scenes")
    if len({c["prompt"].strip() for c in cases}) != len(cases):
        raise ValueError("Repeated prompt")
    for c in cases:
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,40}", c["name"]) or not c["prompt"].strip():
            raise ValueError("Invalid scene name or empty prompt")
        if type(c["seed"]) is not int or not 0 <= c["seed"] < 2**63:
            raise ValueError("Seed must be an unsigned 63-bit integer")
    for key in ("name", "seed"):
        if len({c[key] for c in cases}) != len(cases):
            raise ValueError(f"Duplicate {key}")


def routes(n, adapters=len(STEPS)):
    """Checkpoint-major, adjacent unconditional and positive branches per scene."""
    return [
        (adapter, j, text) for adapter in range(adapters) for j in range(n) for text in (0, j + 1)
    ]


def validate_outputs(rows):
    if Counter((r["scene"], int(r["step"])) for r in rows) != Counter(product(SCENES, STEPS)):
        raise ValueError("Expected one output per scene and checkpoint")
    for r in rows:
        if int(r["seed"]) != SCENES[r["scene"]]:
            raise ValueError("Seed mismatch within panel")
        if (int(r["width"]), int(r["height"])) != SIZE:
            raise ValueError("Output dimensions changed")
        if not 0 < float(r["rgb_sd"]) <= 127.5:
            raise ValueError("Invalid pixel spread")
    for scene in SCENES:
        if sorted(int(r["order"]) for r in rows if r["scene"] == scene) != [1, 2, 3, 4]:
            raise ValueError("Invalid review order")


def validate_timings(rows):
    if [int(r["iteration"]) for r in rows] != list(range(1, N + 1)):
        raise ValueError("Incomplete trajectory")
    for r in rows:
        elapsed = float(r["seconds"])
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid iteration time")
        if not 0 < int(r["peak_allocated_mib"]) <= int(r["peak_reserved_mib"]):
            raise ValueError("Inconsistent peak counters")
        if int(r["verified"]) != MODULES:
            raise ValueError("Missing first-pass matrix verification")
