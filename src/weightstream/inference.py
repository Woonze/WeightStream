"""Forward-only memory placement and complete BF16 cache construction."""

import shutil
import time
from pathlib import Path

from .planner import Profile
from .storage import read_index, spans, write_cache


def build_cache(model: Path, dest: Path, reserve_gib=10):
    model = model.resolve(strict=True)
    dest = dest.resolve()
    if reserve_gib < 0:
        raise ValueError("Negative reserve")
    if dest.exists():
        raise FileExistsError("Use a new folder for the cache")
    regions = list(spans(model).values())
    dest.parent.mkdir(parents=True, exist_ok=True)
    required = sum(size for _, size in regions) + reserve_gib * 1024**3
    if shutil.disk_usage(dest.parent).free < required:
        raise OSError("Insufficient space to preserve requested reserve")
    start = time.perf_counter()
    temp = dest.with_name(dest.name + ".building")
    temp.mkdir()
    manifest = write_cache(model, temp, regions, "hot")
    blocks, kind = read_index(model, temp, regions)
    if kind != "hot" or len(blocks) != 32:
        raise ValueError("Incomplete block cache")
    temp.rename(dest)
    print(f"{len(blocks)} blocks, {manifest['size']} bytes, {time.perf_counter()-start:.3f}s")


def placement(available_mib, free_gpu_mib, images, *, units=None, gpu_cap=3):
    """Estimate for 896 x 1120, one prompt per image, two CFG branches."""
    if not 1 <= images <= 12 or not 0 <= gpu_cap <= 3:
        raise ValueError("Invalid image count or resident block limit")
    if units is None:
        units = min(25, max(0, (available_mib - 2120) // 305))
    if not 0 <= units <= 25:
        raise ValueError("Expected 0 to 25 host units")
    double = min(3, units // 6)
    profile = Profile("balanced", 2, double, units - double * 2, 16, 4, True)
    allowance = 5500 + (images - 1) * 144
    resident = min(gpu_cap, max(0, (free_gpu_mib - allowance) // 416))
    return profile, resident


def host_ranks(indices, capacity, packed_ids):
    """Spend host RAM on uncompressed reads first. Return ranks in the streaming ring."""
    if not 0 <= capacity <= len(indices):
        raise ValueError("Invalid host capacity")
    order = sorted(range(len(indices)), key=lambda rank: (indices[rank] in packed_ids, rank))
    return frozenset(order[:capacity])


def forward_order(rank, count):
    """Look ahead across the last-to-first transition of a forward pass."""
    return ((rank + distance) % count for distance in range(1, count))
