"""Read the native Klein layout and build a bounded, independently verified disk cache."""

import json
import math
import os
import shutil
import zlib

from .codec import UNIT, encode
from .locality import LEGACY, priorities
from .planner import MIB, PACK_BUDGET

ALIGN = 4096


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def header(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 2 <= n <= min(size - 8, 16 * MIB):
            raise ValueError("Invalid safetensors header size")
        h = json.loads(f.read(n))
    if not isinstance(h, dict):
        raise ValueError("Expected tensor dictionary")
    h.pop("__metadata__", None)
    ranges = []
    for name, v in h.items():
        a, b = v["data_offsets"]
        shape = v["shape"]
        if (
            v["dtype"] != "BF16"
            or not all(type(i) is int and i > 0 for i in shape)
            or not (type(a) is int and type(b) is int and 0 <= a < b <= size - n - 8)
            or b - a != 2 * math.prod(shape)
        ):
            raise ValueError(f"Bad shape, offset or non-BF16 tensor: {name}")
        ranges.append((a, b))
    end = 0
    for a, b in sorted(ranges):
        if a != end:
            raise ValueError("Overlapping or discontinuous tensor storage")
        end = b
    if n + 8 + end != size or (n + 8) % 2:
        raise ValueError("Inconsistent safetensors length")
    return n + 8, h


def spans(path):
    start, h = header(path)
    mapping = {}
    for kind, count, expected in [("double", 8, 8), ("single", 24, 2)]:
        for i in range(count):
            prefix = f"{kind}_blocks.{i}."
            offsets = [
                v["data_offsets"]
                for k, v in h.items()
                if k.startswith(prefix) and k.endswith(".weight")
            ]
            if len(offsets) != expected or sum(b - a for a, b in offsets) != expected_bytes(kind):
                raise ValueError(f"Expected native FLUX.2 Klein Base 9B at {prefix}")
            pos = (start + min(a for a, b in offsets)) // ALIGN * ALIGN
            length = align(start + max(b for a, b in offsets) - pos)
            if pos + length > path.stat().st_size or length > expected_bytes(kind) + 2 * ALIGN:
                raise ValueError("Unsupported block alignment or layout")
            mapping[kind, i] = (pos, length)
    return mapping


def expected_bytes(kind):
    return (832 if kind == "double" else 416) * MIB


def identity(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns]


def build_cache(model, folder, reserve, candidates, policy, budget):
    layout = spans(model)
    if not 0 < budget <= PACK_BUDGET or shutil.disk_usage(folder).free < (budget + reserve) * MIB:
        raise OSError("Insufficient space for cache and checkpoint reserve")
    keys = LEGACY if policy == "legacy" else priorities(candidates)
    kind = "hot" if policy == "adaptive" else "codec"
    manifest = write_cache(model, folder, [layout[k] for k in keys], kind, budget * MIB)
    return {
        "policy": policy,
        "budget_mib": budget,
        "file_bytes": manifest["size"],
        "packed_blocks": [
            f"{k[0]}.{k[1]}" for k in keys if str(layout[k][0]) in manifest["blocks"]
        ],
    }


def write_cache(model, folder, regions, kind="codec", budget=None):
    if kind not in ("codec", "hot"):
        raise ValueError("Invalid cache codec")
    original = identity(model)
    index = {}
    dest = folder / "blocks.bin"
    with model.open("rb") as f, dest.open("xb") as w:
        for pos, count in regions:
            begin = w.tell()
            # Even the shortest valid payload needs 11 or 12 bits per word.
            if budget is not None and begin + count * (11 if kind == "hot" else 12) // 16 > budget:
                continue
            f.seek(pos)
            parts = []
            for rel in range(0, count, UNIT):
                n = min(count - rel, UNIT)
                raw = f.read(n)
                if len(raw) != n:
                    raise OSError("Truncated source")
                data, fallback = encode(raw, kind)
                code_size = 0 if fallback else len(data)
                body = data.ljust(align(len(data)), b"\x00")
                if budget is not None and w.tell() + len(body) > budget:
                    # Incompressible data can exceed the estimate. Never keep a partial span.
                    w.seek(begin)
                    w.truncate()
                    break
                parts.append([w.tell(), len(body), code_size, zlib.crc32(body)])
                if w.write(body) != len(body):
                    raise OSError("Short cache write")
            else:
                index[str(pos)] = {"count": count, "parts": parts}
        w.flush()
        os.fsync(w.fileno())
    if identity(model) != original:
        raise OSError("Model changed during cache creation")
    manifest = {
        "version": 2,
        "codec": kind,
        "model": str(model),
        "original": original,
        "blocks": index,
        "size": dest.stat().st_size,
    }
    # The manifest is the commit marker. Do not publish it after a short write.
    with dest.open("rb") as f:
        for v in index.values():
            for pos, length, _, crc in v["parts"]:
                if f.tell() != pos or zlib.crc32(f.read(length)) != crc:
                    raise OSError("Disk cache verification failed")
    with (folder / "blocks.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f)
    return manifest


def read_index(model, folder, regions, *, subset=False):
    index = json.loads((folder / "blocks.json").read_text(encoding="utf-8"))
    if (
        index["version"] != 2
        or index.get("codec") not in ("hot", "codec")
        or index["model"] != str(model)
        or index["original"] != identity(model)
        or index["size"] != (folder / "blocks.bin").stat().st_size
    ):
        raise ValueError("Stale cache. Recalibrate in a new directory.")
    if subset:
        allowed = {str(pos): (pos, n) for pos, n in regions}
        if not set(index["blocks"]) <= allowed.keys():
            raise ValueError("Unknown packed span")
        regions = [allowed[key] for key in index["blocks"]]
    cursor = 0
    for pos, count in regions:
        group = index["blocks"][str(pos)]
        if group["count"] != count or len(group["parts"]) != math.ceil(count / UNIT):
            raise ValueError("Wrong block span")
        for j, part in enumerate(group["parts"]):
            offset, n, sz, crc = part
            dest = min(UNIT, count - j * UNIT)
            if (
                not all(type(i) is int for i in part)
                or offset != cursor
                or not 0 <= sz <= dest
                or n != align(sz or dest)
                or n > UNIT
                or not 0 <= crc <= 0xFFFFFFFF
            ):
                raise ValueError("Invalid packed chunk")
            cursor += n
    if cursor != index["size"] or len(regions) != len(index["blocks"]):
        raise ValueError("Unexpected cache contents")
    return index["blocks"], index["codec"]


def load_cache(model, folder, regions):
    return read_index(model, folder, regions)[0]
