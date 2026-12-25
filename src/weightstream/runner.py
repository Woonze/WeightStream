"""Run an identical LoRA recipe in a clean process for every candidate."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
from pathlib import Path

from . import __version__, control
from .codec import library
from .continuation import preflight
from .coverage import has_large, score
from .planner import PACK_BUDGET, Profile, choose, detect, plan
from .storage import build_cache, identity, spans


@dataclass(frozen=True)
class Recipe:
    model: Path
    vae: Path
    dataset: Path
    work_dir: Path
    steps: int = 2000
    save_every: int = 200
    seed: int = 42
    learning_rate: float = 1e-4
    gpu: int = 0
    disk_cache: bool = True
    cache_policy: str = "adaptive"
    probe_sampling: str = "natural"
    allocator: str = "round16"

    @property
    def reserve(self):
        return 1100 + 320 * (1 + self.steps // self.save_every)

    def signature(self):
        info = [
            __version__,
            asdict(self),
            identity(self.model),
            identity(self.vae),
            hashlib.sha256(self.dataset.read_bytes()).hexdigest(),
        ]
        return hashlib.sha256(json.dumps(info, default=str).encode()).hexdigest()


def read_recipe(path):
    path = Path(path).resolve()
    values = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    for name in ("model", "vae", "dataset", "work_dir"):
        if not isinstance(values.get(name), str) or not values[name]:
            raise ValueError(f"Missing path: {name}")
        values[name] = (path.parent / Path(values[name]).expanduser()).resolve()
    try:
        cfg = Recipe(**values)
    except TypeError as exc:
        raise ValueError(f"Invalid recipe: {exc}") from exc
    if not all(type(v) is int for v in (cfg.steps, cfg.save_every, cfg.seed, cfg.gpu)) or (
        cfg.steps < 4
        or cfg.save_every < 1
        or cfg.seed < 0
        or cfg.gpu < 0
        or type(cfg.disk_cache) is not bool
        or cfg.cache_policy not in ("adaptive", "legacy", "reordered")
        or cfg.probe_sampling not in ("natural", "coverage")
        or cfg.allocator not in ("round16", "default")
        or type(cfg.learning_rate) not in (int, float)
        or not math.isfinite(cfg.learning_rate)
        or cfg.learning_rate <= 0
    ):
        raise ValueError("Invalid training parameters")
    for p in (cfg.dataset, cfg.vae, cfg.model):
        if not p.is_file():
            raise FileNotFoundError(p)
    spans(cfg.model)
    return cfg


def save(path, data):
    staging = path.with_suffix(".tmp")
    with staging.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(staging, path)


def command(cfg, profile, folder, count):
    args = [
        "--model_version",
        "klein-base-9b",
        "--dit",
        str(cfg.model),
        "--vae",
        str(cfg.vae),
        "--dataset_config",
        str(cfg.dataset),
        "--sdpa",
        "--mixed_precision",
        "bf16",
        "--timestep_sampling",
        "flux2_shift",
        "--weighting_scheme",
        "none",
        "--optimizer_type",
        "adamw8bit",
        "--learning_rate",
        str(cfg.learning_rate),
        "--gradient_checkpointing",
        "--max_data_loader_n_workers",
        "0",
        "--network_module",
        "networks.lora_flux_2",
        "--network_dim",
        "32",
        "--network_alpha",
        "32",
        "--max_train_steps",
        # Also bound the probe if an upstream change bypasses our progress hook.
        str(count + 2 if count else cfg.steps),
        "--save_every_n_steps",
        str(cfg.steps + 1 if count else cfg.save_every),
        "--seed",
        str(cfg.seed),
        "--output_dir",
        str(folder),
        "--output_name",
        "klein-r32",
    ]
    if profile.ring:
        args += [
            "--blocks_to_swap",
            "16",
            "--block_swap_h2d_only",
            "--block_swap_ring_size",
            str(profile.ring),
        ]
    if profile.cpu_blocks:
        args += ["--gradient_checkpointing_cpu_offload"]
    return args


def isolated(cfg, profile, folder, cache, count, timeout, uuid, run=None):
    folder.mkdir()
    job = dict(recipe=asdict(cfg), profile=asdict(profile), cache=cache, count=count)
    if run is not None:
        job["run"] = run
    job["recipe"] = {k: str(v) if isinstance(v, Path) else v for k, v in job["recipe"].items()}
    save(folder / "job.json", job)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": uuid,
        "PYTHONUTF8": "1",
        "WANDB_MODE": "disabled",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "OMP_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    }
    # PyTorch reads its allocator options on import. Match calibration, production
    # and resume even if the caller changed shell or inherited the older alias.
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.pop("PYTORCH_ALLOC_CONF", None)
    if cfg.allocator == "round16":
        env["PYTORCH_ALLOC_CONF"] = "backend:native,roundup_power2_divisions:16"
    argv = [sys.executable, "-u", "-m", "weightstream.worker", str(folder)]
    try:
        # Keep training progress visible. Detailed probe traces stay local.
        if count:
            with (folder / "probe.log").open("x", encoding="utf8") as log:
                subprocess.run(
                    argv,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=timeout,
                )
        else:
            subprocess.run(argv, env=env, check=True)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        if not count:
            raise
        return dict(
            name=profile.name,
            status="timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed",
        )
    result = folder / "result.json"
    if not result.exists():
        if not count:
            raise RuntimeError("Trainer ended without a final record")
        return dict(name=profile.name, status="incomplete")
    data = json.loads(result.read_text())
    start = run["start"] if run else 0
    paused = bool(run and not count and data.get("status") == "paused")
    if (
        data.get("name") != profile.name
        or (not paused and data.get("status") != "ok")
        or (not paused and data.get("steps") != (count + 1 if count else cfg.steps))
        or (paused and not start < data["steps"] < cfg.steps)
        or (profile.ring and data.get("matrices") != 112)
        or len(data.get("seconds", [])) != data["steps"] - start - 1
    ):
        if count:
            return {"name": profile.name, "status": "incomplete"}
        raise RuntimeError("Incomplete run or weight audit")
    return data


def gpu_uuid(gpu):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()


def check_environment():
    required = ("torch", "musubi_tuner", "bitsandbytes", "accelerate", "tqdm")
    missing = [name for name in required if find_spec(name) is None]
    if missing:
        raise RuntimeError(
            "Activate the Musubi environment. Missing packages: " + ", ".join(missing)
        )
    package = find_spec("musubi_tuner").submodule_search_locations
    if not package:
        raise RuntimeError("Cannot locate the Musubi trainer sources")
    preflight(Path(next(iter(package))) / "training" / "trainer_base.py")


def prepare(cfg, count, timeout):
    if count < 2 or count + 1 >= cfg.steps or timeout < 1:
        raise ValueError(
            "Choose >=2 timed steps, leave one warm-up and finish before the final step"
        )
    hw = detect(cfg.work_dir, cfg.gpu)
    candidates = plan(hw, cfg.reserve)
    check_environment()
    uuid = gpu_uuid(cfg.gpu)
    for name in ("codec", "hot"):
        library(name)
    return hw, candidates, uuid


def recheck(cfg, profile, uuid, *, completed=0):
    """Cache creation can take minutes. Check the device again before loading CUDA."""
    hw = detect(cfg.work_dir, cfg.gpu)
    if hw.utilization >= 35:
        # A driver sample can still include the child that just exited.
        time.sleep(1.5)
        hw = detect(cfg.work_dir, cfg.gpu)
    if gpu_uuid(cfg.gpu) != uuid:
        raise ValueError("GPU changed. Calibrate again.")
    reserve = cfg.reserve - 320 * (completed // cfg.save_every)
    if completed:
        # The previous pause already consumed storage. Require room for exports
        # and scratch here. A new pause checks the full allowance independently.
        reserve -= 950
    if profile.name not in {p.name for p in plan(hw, reserve)} or (
        profile.units * (295 if profile.dense else 312) + 2250 > hw.available_mib
    ):
        raise ValueError("The selected profile no longer fits. Free resources or recalibrate.")


def compare(cfg, count, timeout, name="balanced", reverse=False, axis="cache"):
    """Compare two cache policies using identical frozen placement and one cache at a time."""
    hw, candidates, uuid = prepare(cfg, count, timeout)
    if axis == "activations":
        if name != "balanced" or cfg.probe_sampling != "coverage":
            raise ValueError(
                "Activation comparison requires the balanced profile and probe_sampling = 'coverage'"
            )
        return compare_activations(cfg, count, timeout, reverse, hw, candidates, uuid)
    if axis != "cache":
        raise ValueError("Invalid comparison axis")
    profile = next((p for p in candidates if p.name == name and p.ring), None)
    if not profile:
        raise ValueError(f"No eligible streaming profile named {name}")
    if not cfg.disk_cache or hw.disk_free_mib < cfg.reserve + PACK_BUDGET:
        raise ValueError("Comparison requires disk_cache and 5500 MiB beyond the output reserve")
    root = cfg.work_dir
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "version": __version__,
        "profile": asdict(profile),
        "device": asdict(hw),
        "signature": cfg.signature(),
        "trials": {},
    }
    order = ("legacy", "adaptive")
    for policy in reversed(order) if reverse else order:
        print(f"Comparing {policy} on {name}", flush=True)
        if cfg.signature() != report["signature"] or gpu_uuid(cfg.gpu) != uuid:
            raise ValueError("Inputs or device changed during comparison")
        # A temporary cache is disposable. Keep job logs, measurements and the report.
        with tempfile.TemporaryDirectory(dir=root, prefix="probe-cache-") as tmp:
            probe = replace(cfg, work_dir=Path(tmp), cache_policy=policy)
            started = time.monotonic()
            info = build_cache(
                cfg.model, probe.work_dir, cfg.reserve, candidates, policy, PACK_BUDGET
            )
            info["build_seconds"] = round(time.monotonic() - started, 3)
            recheck(cfg, profile, uuid)
            result = isolated(probe, profile, root / policy, True, count, timeout, uuid)
        report["trials"][policy] = {"cache": info, "result": result}
        save(root / "comparison.json", report)
    return finish_comparison(root, report, order)


def compare_activations(cfg, count, timeout, reverse, hw, candidates, uuid):
    """Keep weight placement and one shared cache fixed across activation policies."""
    profiles = {p.name: p for p in candidates}
    order = ("balanced", "shape-guard")
    if not all(name in profiles for name in order):
        raise ValueError("Both streaming profiles must fit the current device")
    a, b = (profiles[k] for k in order)
    if replace(a, name=b.name) != b:
        raise ValueError("Activation test requires identical cache and ring settings")
    root = cfg.work_dir
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "axis": "activations",
        "version": __version__,
        "device": asdict(hw),
        "signature": cfg.signature(),
        "trials": {},
    }
    with tempfile.TemporaryDirectory(dir=root, prefix="probe-cache-") as tmp:
        probe = replace(cfg, work_dir=Path(tmp))
        budget = min(PACK_BUDGET, hw.disk_free_mib - cfg.reserve)
        enabled = cfg.disk_cache and budget >= (
            PACK_BUDGET if cfg.cache_policy == "legacy" else 512
        )
        if enabled:
            info = build_cache(
                cfg.model, probe.work_dir, cfg.reserve, candidates, cfg.cache_policy, budget
            )
            report["cache"] = info
            enabled = bool(info["file_bytes"])
        for name in reversed(order) if reverse else order:
            if cfg.signature() != report["signature"]:
                raise ValueError("Inputs changed during comparison")
            profile = profiles[name]
            recheck(cfg, profile, uuid)
            print(f"Testing activation placement on {name}", flush=True)
            result = isolated(probe, profile, root / name, enabled, count, timeout, uuid)
            report["trials"][name] = {"profile": asdict(profile), "result": result}
            save(root / "comparison.json", report)
    return finish_comparison(root, report, order)


def finish_comparison(root, report, order):
    runs = [report["trials"][p]["result"] for p in order]
    for result in runs:
        choose([result])
    if runs[0].get("shapes") != runs[1].get("shapes"):
        raise ValueError("Mismatched resolution order. Refusing to report a speedup.")
    if all(r.get("probe_losses") for r in runs):
        report["max_abs_running_loss_delta"] = max(
            abs(a - b)
            for a, b in zip(runs[0]["probe_losses"], runs[1]["probe_losses"], strict=True)
        )
    if report.get("axis") == "activations":
        if not all(r.get("weighted") for r in runs) or not has_large(runs[0]["buckets"]):
            raise ValueError("No measured image reached the 4096-token threshold")
        report["by_resolution"] = {
            k: [r["buckets"][k]["mean_s"] for r in runs] for k in runs[0]["buckets"]
        }
    a, b = (score(r) for r in runs)
    report["means_s"] = dict(zip(order, (a, b)))
    report["speedup"] = a / b
    save(root / "comparison.json", report)
    return report


def optimize(cfg, count, timeout):
    hw, candidates, uuid = prepare(cfg, count, timeout)
    root = cfg.work_dir
    root.mkdir(parents=True, exist_ok=False)
    budget = min(PACK_BUDGET, hw.disk_free_mib - cfg.reserve)
    cache = cfg.disk_cache and budget >= (PACK_BUDGET if cfg.cache_policy == "legacy" else 512)
    cache_info = None
    if cache:
        print("Building the verified disk cache once for all profiles...", flush=True)
        start = time.monotonic()
        cache_info = build_cache(cfg.model, root, cfg.reserve, candidates, cfg.cache_policy, budget)
        cache_info["build_seconds"] = round(time.monotonic() - start, 3)
        cache = bool(cache_info["file_bytes"])
    else:
        print("Reading uncached blocks directly from the source file.")
    report = dict(
        version=__version__,
        device=asdict(hw),
        signature=cfg.signature(),
        cache_info=cache_info,
        allocator=cfg.allocator,
        cache=cache,
        candidates=[asdict(p) for p in candidates],
        trials=[],
        gpu_uuid=uuid,
    )
    started = time.monotonic()
    reference_shapes = None
    for profile in candidates:
        if (
            profile.name == "shape-guard"
            and reference_shapes
            and not has_large(reference_shapes[1:])
        ):
            report["trials"].append(
                {"name": profile.name, "status": "skipped", "reason": "No large timed shape"}
            )
            save(root / "report.json", report)
            continue
        print(f"Testing {profile.name} ({count} timed steps)", flush=True)
        try:
            recheck(cfg, profile, uuid)
        except ValueError as exc:
            result = {"name": profile.name, "status": "blocked", "reason": str(exc)}
        else:
            result = isolated(cfg, profile, root / profile.name, cache, count, timeout, uuid)
        if result["status"] == "ok" and result.get("shapes"):
            if profile.name == "shape-guard" and not has_large(result["shapes"][1:]):
                result["status"] = "no-large-shape"
            if reference_shapes is None:
                reference_shapes = result["shapes"]
            elif reference_shapes != result["shapes"]:
                result["status"] = "shape-mismatch"
        print(profile.name, result["status"], result.get("seconds", ""), flush=True)
        report["trials"].append(result)
        report["elapsed_s"] = round(time.monotonic() - started, 2)
        save(root / "report.json", report)
    best = choose(report["trials"])
    winner = next(p for p in candidates if p.name == best)
    save(
        root / "selection.json",
        dict(
            signature=report["signature"],
            gpu_uuid=uuid,
            profile=asdict(winner),
            allocator=cfg.allocator,
            cache=cache,
        ),
    )
    return report, best


def train(cfg, *, resume=False, pause_at=None):
    selection = json.loads((cfg.work_dir / "selection.json").read_text())
    if selection["signature"] != cfg.signature() or selection.get("allocator") != cfg.allocator:
        raise ValueError("Recipe or file changed. Calibrate again.")
    uuid = selection["gpu_uuid"]
    profile = Profile(**selection["profile"])
    completed = control.read(cfg.work_dir / "run.json")["step"] if resume else 0
    if not 0 <= completed < cfg.steps:
        raise ValueError("This run has already finished or has an invalid cursor")
    recheck(cfg, profile, uuid, completed=completed)
    check_environment()

    def launch(folder, run):
        return isolated(cfg, profile, folder, selection["cache"], 0, None, uuid, run)

    return control.run_job(cfg, selection, resume, pause_at, launch)
