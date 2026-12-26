"""WeightStream console. Status and pause requests never initialize CUDA."""

import argparse
import json
import statistics
import subprocess
import sys
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

from . import __version__, control
from .codec import encode
from .coverage import score
from .planner import PACK_BUDGET, RESERVE, choose, detect, plan
from .runner import compare, optimize, read_recipe, train


def parser():
    cli = argparse.ArgumentParser(
        prog="weightstream",
        description="Calibrate BF16 weight streaming for FLUX.2 Klein Base 9B.",
    )
    cli.add_argument("--version", action="version", version=__version__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("demo", help="Replay historical timings without a model or GPU")
    sub.add_parser("selftest", help="Compile both codecs locally and verify round trips")
    pack = sub.add_parser("pack-inference", help="Create a full lossless Klein inference cache")
    pack.add_argument("model", type=Path)
    pack.add_argument("dest", type=Path)
    pack.add_argument("--reserve-gib", type=int, default=10)
    for action, help_text in [
        ("doctor", "Read a hardware snapshot without initializing CUDA"),
        ("plan", "List feasible candidates without running them"),
        ("optimize", "Benchmark on real data in isolated GPU processes"),
        ("compare", "Compare cache or activation policies on an idle GPU"),
        ("train", "Start a new training run from a saved calibration"),
        ("pause", "Request a verified pause after a completed optimizer update"),
        ("status", "Inspect a training run without loading CUDA"),
        ("resume", "Continue from a verified WeightStream pause"),
    ]:
        p = sub.add_parser(action, help=help_text)
        if action in ("doctor", "plan"):
            p.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi index")
            p.add_argument(
                "--directory",
                type=Path,
                default=Path.cwd(),
                help="Volume for output space estimates",
            )
            p.add_argument("--json", action="store_true")
        if action in ("optimize", "train", "compare", "resume", "pause", "status"):
            p.add_argument("--config", type=Path, required=True, help="Path to the recipe TOML")
        if action in ("train", "resume"):
            p.add_argument("--pause-at", type=int, help="Pause after this absolute step")
        if action == "pause":
            p.add_argument(
                "--at", type=int, help="Absolute step. Default is the next safe boundary."
            )
        if action == "status":
            p.add_argument("--json", action="store_true")
        if action == "compare":
            p.add_argument("--axis", choices=("cache", "activations"), default="cache")
            p.add_argument(
                "--profile", default="balanced", help="Eligible streamed profile to hold fixed"
            )
            p.add_argument("--reverse", action="store_true", help="Run the candidate policy first")
        if action in ("optimize", "compare"):
            p.add_argument(
                "--trial-steps",
                type=int,
                default=4,
                help="Measured steps per candidate after one warm-up",
            )
            p.add_argument(
                "--timeout",
                type=int,
                default=1200,
                help="Seconds per child process, including startup",
            )
    return cli


def survey(opts):
    if opts.gpu < 0:
        raise ValueError("GPU index must be non-negative")
    hw = detect(opts.directory, opts.gpu)
    result = {"hardware": asdict(hw)}
    try:
        candidates = plan(hw)
    except ValueError as exc:
        result["blocked"] = str(exc)
        candidates = []
    if opts.action == "plan":
        result["candidates"] = [asdict(p) for p in candidates]
        result["disk_cache_fits"] = hw.disk_free_mib >= RESERVE + 512
        result["cache_budget_mib"] = (
            min(PACK_BUDGET, hw.disk_free_mib - RESERVE) if result["disk_cache_fits"] else 0
        )
    if opts.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"{hw.system} | {hw.cpu_threads} CPU threads | {hw.gpu} | GPU use {hw.utilization}%")
        print(
            f"Free MiB   VRAM {hw.free_vram_mib}/{hw.vram_mib}   RAM {hw.available_mib}/{hw.ram_mib}   Disk {hw.disk_free_mib}"
        )
        if "blocked" in result:
            print("Blocked:", result["blocked"])
        elif opts.action == "plan":
            print("Estimated profiles for default recipe (no benchmarks run)")
            print("Name               Ring   Host double/single   CPU activations   I/O workers")
            for p in candidates:
                print(
                    f"{p.name:19}{p.ring:4}   {p.double:4}/{p.single:<13}{p.cpu_blocks:10}{p.workers:14}"
                )
            print("Adaptive cache budget (MiB):", result["cache_budget_mib"])
        else:
            print("Hardware screen passed. Use 'plan' to inspect candidates.")
    return 2 if not candidates and opts.action == "plan" else 0


def summary(trials, best, steps):
    for t in trials:
        if t["status"] != "ok":
            continue
        samples = t["seconds"]
        mean = score(t)
        label = "weighted" if t.get("weighted") else "mean"
        print(
            f"{'*' if t['name'] == best else ' '} {t['name']:<18} {len(samples):2} steps  {label} {mean:7.3f}s  median {statistics.median(samples):7.3f}s  {steps * mean / 3600:.2f} h / {steps} steps"
        )
    print("Selected by estimated mean step time:", best)
    print("Linear estimates exclude setup, warm-up and checkpoint overhead.")


def run(opts):
    if opts.action == "pack-inference":
        from .inference import build_cache

        build_cache(opts.model, opts.dest, opts.reserve_gib)
        return 0
    if opts.action in ("doctor", "plan"):
        return survey(opts)
    if opts.action == "demo":
        samples = json.loads(
            files("weightstream").joinpath("replay.json").read_text(encoding="utf-8")
        )
        trials = [{"name": k, "status": "ok", "seconds": v} for k, v in samples.items()]
        print("Offline replay | RTX 4060 prototype | historical timings only")
        summary(trials, choose(trials), 2000)
    elif opts.action == "selftest":
        for kind in ("codec", "hot"):
            data = b"\x00\x3c" * 32768
            packed, raw = encode(data, kind)
            if raw:
                raise RuntimeError("Unexpected fallback for compressible input")
            print(f"{kind:6}  {len(data)} -> {len(packed)} bytes  bit-exact round trip OK")
    else:
        cfg = read_recipe(opts.config)
        if opts.action == "pause":
            at = control.request(cfg, opts.at)
            print("Pause requested for", f"step {at}" if at else "the next completed update")
            print("Wait for status 'paused' before using the GPU.")
        elif opts.action == "status":
            state = control.status(cfg)
            if opts.json:
                print(json.dumps(state, indent=2))
            else:
                print(f"{state['phase']} | {state['step']} / {state['total']} steps")
                if state["phase"] in ("starting", "running") and state.get("pause_at"):
                    print("Scheduled pause at step", state["pause_at"])
                if state.get("pause_error"):
                    print("Pause failed:", state["pause_error"])
                if state.get("snapshot"):
                    print(
                        "Last saved adapter:",
                        cfg.work_dir
                        / "training"
                        / state["snapshot"]["name"]
                        / "adapter.safetensors",
                    )
        elif opts.action == "compare":
            result = compare(
                cfg, opts.trial_steps, opts.timeout, opts.profile, opts.reverse, opts.axis
            )
            print("Mean seconds per step", result["means_s"])
            print(f"Baseline / candidate = {result['speedup']:.3f}x")
            for shape, times in result.get("by_resolution", {}).items():
                print(f"{shape:12} {times[0]:7.3f}s -> {times[1]:7.3f}s")
            print("Saved", cfg.work_dir / "comparison.json")
        elif opts.action == "optimize":
            print("Calibration folder:", cfg.work_dir, flush=True)
            report, best = optimize(cfg, opts.trial_steps, opts.timeout)
            summary(report["trials"], best, cfg.steps)
            print("Saved", cfg.work_dir / "selection.json")
        else:
            result = train(cfg, resume=opts.action == "resume", pause_at=opts.pause_at)
            if result["status"] == "paused":
                print(f"Paused after step {result['steps']}. The GPU worker has exited.")
                print(
                    "Test adapter:",
                    cfg.work_dir / "training" / result["snapshot"]["name"] / "adapter.safetensors",
                )
            else:
                print(f"Completed {result['steps']} steps in {cfg.work_dir / 'training'}")
    return 0


def main():
    try:
        return run(parser().parse_args())
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        print("WeightStream:", exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
