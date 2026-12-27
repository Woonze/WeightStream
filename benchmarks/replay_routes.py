"""Estimate expert bytes on the captured MCT1 prefix. No file reads during generation.
Approximation only: ignores warm-up slots, alignment and CPU-share and starts cold.
"""

import argparse
import heapq
import struct
import math
import re
from collections import Counter
from collections import OrderedDict
from pathlib import Path


def trace(path):
    d = path.read_bytes()
    pos = 0

    def read(fmt):
        nonlocal pos
        rec = struct.unpack_from("<" + fmt, d, pos)
        pos += struct.calcsize("<" + fmt)
        return rec

    magic, layers, top, ng = read("4sIII")
    assert magic == b"MCT1"
    log = (path.parent / "server.log").read_text(encoding="utf8", errors="replace")
    budget = float(re.search(r"MoE cache size =\s*([0-9.]+) MiB", log)[1])
    borrow = re.search(
        r"borrow_create: CUDA0: moved (\d+) layers \(q6_K\) to the compute buffer, (\d+) slots", log
    )
    groups = []
    records = [[] for _ in range(ng)]
    layer_group = {}
    for i in range(ng):
        dev, exp, n = read("III")
        ls = read(str(n) + "I")
        split, total, host, dev_host, align, nw = read("ddQQQI")
        sizes = read(str(nw) + "Q")
        groups.append((sum(sizes) / 2**20, budget * host / dev_host, n))
        layer_group.update({il: i for il in ls})
    if borrow:
        moved, slots = map(int, borrow.groups())
        mib, cap, count = groups[0]
        groups[0] = mib, cap, count - moved
        groups.append((mib, (slots + 1) * mib, moved))
        records.append([])
        for il in sorted(k for k, v in layer_group.items() if v == 0)[-moved:]:
            layer_group[il] = ng
    while pos + 12 <= len(d):
        layer, k, n = read("iii")
        if pos + n * 4 > len(d):
            break
        ids = read(str(n) + "i")
        if n == k and k == top:
            records[layer_group[layer]].append((layer, ids))
    return groups, records


def replay(name, count):
    groups, records = trace(Path(name) / "routing.bin")
    events = []
    sizes = {}
    for (mib, capacity, layers), rec in zip(groups, records):
        limit = int(capacity / mib) - 1
        q = [OrderedDict() for i in range(12)]
        meta = {}
        live = {}
        clock = [0] * 256
        for layer, ids in rec[: count * layers]:
            t = clock[layer]
            missing = []
            for i in ids:
                key = layer * 256 + i
                sizes[key] = mib
                weight, ts = meta.get(key, (0, 0))
                value = weight * math.exp2((ts - t) / 128) + 1
                meta[key] = value, t
                cls = min(11, int(math.log2(value)))
                if key in live:
                    q[live[key]].pop(key)
                    q[cls][key] = 1
                    live[key] = cls
                else:
                    missing.append((key, cls))
            evicted = []
            for key, cls in sorted(missing):
                if len(live) >= limit:
                    victim = None
                    best = -1
                    for c, d in enumerate(q):
                        if d:
                            first = next(iter(d))
                            age = clock[first // 256] - meta[first][1]
                            score = age / (1 << c)
                            if score > best:
                                best = score
                                victim = first
                    q[live.pop(victim)].pop(victim)
                    evicted.append((victim, *meta[victim]))
                q[cls][key] = 1
                live[key] = cls
            clock[layer] += 1
            events.append((t, layer, ids, [k for k, c in missing], evicted))
    return sorted(events), sizes


def sim(events, sizes, ram, policy, pred):
    memory = {}
    pool = []
    used = total = over = 0
    history = {}
    stats = Counter()
    before = ()
    before2 = ()
    end = 0
    for t, layer, ids, miss, evicted in events:
        end = max(t, end)
        need = set(miss) - memory.keys()
        if t >= 96:
            total += sum(sizes[k] for k in need)
            over += sum(sizes[k] for k in miss)
        if pred:
            # Predictor sees only the preceding layer at this stage.
            for val in (
                before[:1],
                before[:2],
                frozenset(before[:3]),
                frozenset(before[:4]),
                (before2[:1], before[:1]),
            ):
                if not val:
                    continue
                kind = "pair" if isinstance(next(iter(val)), tuple) else type(val).__name__
                key = (layer, kind, val)
                if key in history:
                    last, t0 = history[key]
                    if t >= 96:
                        stats[len(val), kind, "n"] += 1
                        stats[len(val), kind, "pred"] += len(last)
                        stats[len(val), kind, "hit"] += len(need.intersection(last))
                history[key] = (need, t)
            before2 = before
            before = ids
        for k in miss:
            if k in memory:
                del memory[k]
                used -= sizes[k]
        for k, freq, ts in evicted:
            rate = {
                "fifo": t,
                "crf": ts + 32 * math.log2(freq),
                "lru": ts,
                "high": ts + 128 * math.log2(freq),
                "future": t + 16 * math.log2(freq),
            }[policy]
            if k in memory:
                used -= sizes[k]
            stamp = rate, t, k
            heapq.heappush(pool, stamp)
            memory[k] = stamp
            used += sizes[k]
            while used > ram:
                item = heapq.heappop(pool)
                v = item[-1]
                if memory.get(v) == item:
                    used -= sizes[v]
                    del memory[v]
    print(ram, policy, "SSD", round(total / (end - 95), 2), "GPU miss", round(over / (end - 95), 2))
    if pred:
        for i, k in ((1, "tuple"), (2, "tuple"), (2, "pair"), (3, "frozenset"), (4, "frozenset")):
            print("lag", k, i, "matches/pred/hit", *(stats[i, k, m] for m in ["n", "pred", "hit"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local b13735 routing.bin and server.log")
    parser.add_argument("count", type=int, nargs="?", default=1300)
    args = parser.parse_args()
    if args.count <= 96:
        parser.error("Use more than 96 tokens")
    data = replay(args.folder, args.count)
    for ram in [3072, 4096]:
        for p in ["fifo", "lru", "crf", "high", "future"]:
            sim(*data, ram, p, ram == 4096 and p == "fifo")
