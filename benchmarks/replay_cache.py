"""Tiny byte-exact cache replay and a separate scheduler microbenchmark. No CUDA."""

import ctypes
import random
import tempfile
import time
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from weightstream.codec import decode, encode, library
from weightstream.locality import FAMILIES, LEGACY, disk_visits, priorities
from weightstream.planner import Profile
from weightstream.storage import read_index, write_cache

REFERENCE = Profile("balanced", 2, 3, 19, 16, 4, True)


def fixture(path):
    # A shared synthetic exponent distribution. No training data. 1/3328 scale.
    rng = random.Random(42)
    words = array("H")
    for i in range(131072):
        exp = rng.randrange(256) if i % 108 == 0 else rng.randrange(114, 122)
        words.append((rng.getrandbits(1) << 15) | (exp << 7) | rng.getrandbits(7))
    layout = {}
    with path.open("xb") as f:
        for kind, n in FAMILIES.items():
            for j in range(n):
                raw = words.tobytes()[: 262144 if kind == "double" else 131072]
                tag = array("H", [0x3C00 + j]).tobytes()
                layout[kind, j] = (f.tell(), len(raw))
                f.write(tag + raw[2:])
    return layout


def check_policy(model, layout, folder, policy):
    folder.mkdir()
    targets = LEGACY if policy == "legacy" else priorities([REFERENCE])
    write_cache(
        model, folder, [layout[k] for k in targets], "hot" if policy == "adaptive" else "codec"
    )
    index, kind = read_index(model, folder, layout.values(), subset=True)
    total = 0
    with model.open("rb") as src, (folder / "blocks.bin").open("rb") as cache:
        for key, times in disk_visits(REFERENCE).items():
            pos, n = layout[key]
            for _ in range(times):
                src.seek(pos)
                expected = src.read(n)
                if str(pos) not in index:
                    total += len(expected)
                    continue
                restored = bytearray()
                for off, length, size, crc in index[str(pos)]["parts"]:
                    cache.seek(off)
                    packed = cache.read(length)
                    total += len(packed)
                    if zlib.crc32(packed) != crc:
                        raise ValueError("CRC mismatch")
                    restored.extend(decode(packed[:size], n, kind) if size else packed)
                if restored != expected:
                    raise ValueError("Decoded bytes differ")
    return total


def queue_probe(repeats=5):
    # Same number of futures as one idealized 3+19 step, including 4 KiB tails.
    # Use tiny native jobs so actual I/O, memory bandwidth and CUDA stay out of the test.
    raw = b"\x00\x3c" * 2048
    encoded, _ = encode(raw, "hot")
    unpack = library("hot").unpackbf
    dest = [ctypes.create_string_buffer(len(raw)) for _ in range(4)]

    def tiny(i):
        if unpack(encoded, len(encoded), dest[i], len(raw) // 2):
            raise ValueError("Unexpected decode error")

    # Total streamed units = 2 * ((8-2)*2 + 24-2) = 68 single-block equivalents.
    # 13 full groups of four jobs per 416 MiB, plus a tail per block visit.
    groups = [4] * (68 * 13) + [1] * (2 * (6 + 22))
    with ThreadPoolExecutor(4) as pool:

        def run(threaded):
            t = time.perf_counter()
            for group in groups:
                if threaded:
                    jobs = [pool.submit(tiny, i) for i in range(group)]
                    for job in jobs:
                        job.result()
                else:
                    for i in range(group):
                        tiny(i)
            return time.perf_counter() - t

        run(True)
        pairs = [(run(False), run(True)) for _ in range(repeats)]
    if not all(d.raw == raw for d in dest):
        raise ValueError("Native task failed")
    return sum(groups), median(x for x, y in pairs), median(y for x, y in pairs)


def main():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "fixture"
        layout = fixture(path)
        for policy in ("legacy", "reordered", "adaptive"):
            n = check_policy(path, layout, Path(d) / policy, policy)
            if policy == "legacy":
                base = n
            print(
                f"{policy:10} {n:8} bytes/step   {100 * (1 - n / base):5.2f}% fewer bytes   bit-exact"
            )
    count, plain, queued = queue_probe()
    print(
        f"{count} tiny native tasks | serial {plain * 1000:.2f} ms | queued {queued * 1000:.2f} ms | difference {(queued - plain) * 1000:.2f} ms"
    )


if __name__ == "__main__":
    main()
