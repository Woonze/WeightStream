"""Replay local H3 tables on CPU. Print counts, never hashes, prompts or sample data."""

import argparse
import contextlib
import io
import json
from pathlib import Path

from weightstream.video import Schedule, load_tensors, read, require


def byte_rows(t):
    import torch

    require(t.ndim == 2, "Expected a matrix")
    return t.contiguous().view(torch.uint8)


def compare_rows(actual, expected, first):
    import torch

    require(actual.shape == expected.shape and actual.dtype == expected.dtype, "Layout changed")
    raw = byte_rows(actual)
    require(torch.equal(raw, byte_rows(expected)), "Reconstructed tensor differs")
    if first is None or first.shape != actual.shape or first.dtype != actual.dtype:
        return 0
    return int((raw == byte_rows(first)).all(dim=1).sum())


def audit(folder, steps=20, blocks=50, hidden=5376, stage=False):
    """Use recorded inputs as the fixture. This does not execute H3 or validate a new job."""
    import torch

    meta = read(folder / "manifest.json")
    schedule = Schedule(folder, "replay", meta["signature"], steps, blocks, stage=stage)
    first = None
    cache_bytes = 0
    reused_bytes = 0
    total_rows = 0
    repeated_rows = 0
    input_rows = []
    # Ref2VA takes a 2688-wide time embedding. Each of six outputs is 5376 wide.
    for step, checksum in enumerate(schedule.hashes):
        cache_bytes += (folder / f"{step}.safetensors").stat().st_size
        table = load_tensors(folder, str(step), checksum)
        require(set(table) == {"input", *map(str, range(blocks))}, "Unexpected table keys")
        x = table["input"]
        input_rows.append(len(x))
        for index in range(blocks):
            name = str(index)
            chunks = schedule.replay(index, x, hidden)
            restored = torch.cat(chunks, dim=-1)
            count = compare_rows(restored, table[name], first[name] if first else None)
            repeated_rows += count
            total_rows += len(restored)
            reused_bytes += count * restored.shape[1] * restored.element_size()
        if first is None:
            first = table
        del table
    schedule.finish()
    require(not stage or schedule.staged_steps == steps, "Incomplete CPU packing audit")
    return {
        "packed_steps": schedule.staged_steps,
        "steps": steps,
        "blocks": blocks,
        "projection_calls": schedule.tick,
        "input_rows": sorted(set(input_rows)),
        "projection_width": hidden,
        "projection_rows": total_rows,
        "rows_matching_step_one": repeated_rows,
        "table_file_bytes": cache_bytes,
        "matching_payload_bytes": reused_bytes,
    }


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--stage-tables", action="store_true", help="Audit packed CPU replay")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        counts = audit(args.cache, stage=args.stage_tables)
    print(json.dumps(counts, indent=2))
