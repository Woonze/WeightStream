"""Subprocess entry point. The Musubi hooks live only as long as this process."""

import csv
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .continuation import Continuation, Paused
from .control import lock
from .coverage import ShapeTrace, breakdown
from .planner import Profile
from .runner import Recipe, command, save


def counters(audit):
    """Monotonic, per-family totals. Copy work can overlap the host wait."""
    return {
        "raw_mib": sum(x.copier.source_bytes for x in audit) / 2**20,
        "packed_mib": sum(x.copier.cache_bytes for x in audit) / 2**20,
        "io_wait_s": sum(x.copier.io_wait_s for x in audit),
        "host_wait_s": sum(x.host_wait_s for x in audit),
        "submit_s": sum(x.copier.submit_s for x in audit),
        "prefetch_resets": sum(x.copier.resets for x in audit),
    }


def main(folder):
    with lock(folder, "segment.lock"):
        job = json.loads((folder / "job.json").read_text())
        root = Path(job["recipe"]["work_dir"])
        with lock(root, "worker.lock") if "run" in job else nullcontext():
            return execute(folder, job)


def execute(folder, job):
    params = job["recipe"]
    for k in ("model", "dataset", "vae", "work_dir"):
        params[k] = Path(params[k])
    cfg = Recipe(**params)
    session = Continuation(cfg, job["run"], folder) if "run" in job else None
    profile = Profile(**job["profile"])
    count = job["count"]
    import torch
    import tqdm
    from musubi_tuner import flux_2_train_network as trainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA build with native BF16 is required")
    audit = []
    if profile.ring:
        from .adapter import install

        audit = install(profile, cfg.model, cfg.work_dir if job["cache"] else None)
    sys.argv = ["flux_2_train_network.py", *command(cfg, profile, folder, count)]
    times = []
    trace = ShapeTrace()
    peaks = []
    probe_losses = []
    initial = previous = None
    last = None
    start = session.start if session else 0
    step = start
    original = tqdm.tqdm.set_postfix

    def finish():
        large = sum(getattr(x, "large_forwards", 0) for x in audit)
        if profile.name == "shape-guard" and large != sum(
            w * h >= 1024**2 for w, h in (map(int, k.split("x")) for k in trace.shapes)
        ):
            raise RuntimeError("Unexpected activation placement count")
        save(
            folder / "result.json",
            dict(
                name=profile.name,
                status="paused" if session and session.snapshot else "ok",
                snapshot=session.snapshot if session else None,
                start=start,
                steps=step,
                seconds=times,
                shapes=trace.shapes,
                weighted=bool(trace.weights),
                guarded_forwards=large,
                probe_losses=probe_losses,
                buckets=breakdown(trace.shapes[1:], times, trace.weights),
                mean_stream={
                    k: round((previous[k] - v) / len(times), 6) for k, v in initial.items() if times
                },
                matrices=sum(x.verified for x in audit),
                peak_mib=max(peaks),
                bucket_peak_mib={
                    k: max(p for s, p in zip(trace.shapes[1:], peaks[1:]) if s == k)
                    for k in sorted(set(trace.shapes[1:]))
                },
            ),
        )

    with (folder / "steps.csv").open("x", newline="", buffering=1) as log:
        wr = csv.writer(log)
        wr.writerow(
            (
                "step",
                "seconds",
                "average_loss",
                "reserved_mib",
                "resolution",
                "allocated_mib",
                "peak_allocated_mib",
                "peak_reserved_mib",
                "unix_time",
                *counters([]),
            )
        )

        def post(bar, *args, **kw):
            nonlocal last, step, initial, previous
            if bar.desc == "steps" and "avr_loss" in kw and bar.n > step:
                torch.cuda.synchronize()
                now = time.monotonic()
                loss = float(kw["avr_loss"])
                if count:
                    probe_losses.append(loss)
                if not math.isfinite(loss) or bar.n != step + 1:
                    raise RuntimeError("Invalid loss or skipped progress callback")
                step = bar.n
                resolution = trace.current(step - start)
                peaks.append(torch.cuda.max_memory_allocated() // 2**20)
                reserved_peak = torch.cuda.max_memory_reserved() // 2**20
                torch.cuda.reset_peak_memory_stats()
                if profile.ring and sum(x.verified for x in audit) != 112:
                    raise RuntimeError("Missing GPU weight checks")
                if last is not None:
                    times.append(round(now - last, 6))
                snapshot = counters(audit)
                if initial is None:
                    initial = snapshot
                wr.writerow(
                    (
                        step,
                        times[-1] if times else "",
                        loss,
                        torch.cuda.memory_reserved() // 2**20,
                        resolution,
                        torch.cuda.memory_allocated() // 2**20,
                        peaks[-1],
                        reserved_peak,
                        round(time.time(), 3),
                        *(
                            round(v - previous[k], 6) if previous is not None else ""
                            for k, v in snapshot.items()
                        ),
                    )
                )
                last = now
                previous = snapshot
                if count and step == count + 1:
                    finish()
                    raise SystemExit(0)
            return original(bar, *args, **kw)

        tqdm.tqdm.set_postfix = post
        try:
            cls = trainer.Flux2NetworkTrainer
            with (
                trace.track(cls, count, cfg.probe_sampling == "coverage"),
                session.install(cls) if session else nullcontext(),
            ):
                trainer.main()
        except Paused:
            if not session or not session.snapshot:
                raise RuntimeError("Trainer exited before confirming a snapshot")
            finish()
            return
        finally:
            tqdm.tqdm.set_postfix = original
    if count or step != cfg.steps:
        raise RuntimeError("Incomplete run. Check Musubi compatibility.")
    finish()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
