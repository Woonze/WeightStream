"""Single-job Qwen-Image 2.1 residency and prefix experiments for WanGP.

This module runs only in a dedicated CLI worker. The stock observer, preload
and prefix paths all emit the same step hashes. No tensor persists across jobs.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.machinery
import inspect
import json
import os
import runpy
import sys
import time
from pathlib import Path


def validate(task):
    if task.get("model_type") != "qwen_image_21_7B" or task.get("image_mode") != 1:
        raise ValueError("Expected a single Qwen Image 2.1 7B still")
    if task.get("batch_size", 1) != 1 or task.get("repeat_generation", 1) != 1:
        raise ValueError("One request per worker")
    if task.get("activated_loras") or task.get("skip_steps_cache_type"):
        raise ValueError("Use a static base model and the complete schedule")
    if (task.get("custom_settings") or {}).get("qwen21_kv_cache", "Disabled") != "Disabled":
        raise ValueError("Turn off the quantized KV cache before comparison")
    if task.get("sample_solver", "default") != "default" or task.get("input_masks"):
        raise ValueError("Only ordinary Euler generations are supported")
    if not isinstance(task.get("seed"), int) or task["seed"] < 0:
        raise ValueError("Pin the seed")
    if not 2 <= task.get("num_inference_steps", 0) <= 150:
        raise ValueError("Specify the step count")


def budget(free_mib, refs, prefix):
    """Transformer preload in MiB. Leave workspace for two live CFG states."""
    reserve = 3072 + max(0, refs - 1) * 768 + (512 if prefix else 0)
    return max(100, min(4096, (free_mib - reserve) // 256 * 256))


def difference(left, right):
    """Return the first mismatching 1-based step, 'output' or None."""
    if not left.get("steps") or not right.get("steps"):
        raise ValueError("Missing steps")
    if left.get("task") != right.get("task") or not left.get("task"):
        raise ValueError("Not the same task")
    for run in (left, right):
        if len(run["steps"]) != run.get("expected") or not run.get("output"):
            raise ValueError("Incomplete trajectory")
    if left["expected"] != right["expected"]:
        raise ValueError("Incompatible schedules")
    for i, (a, b) in enumerate(zip(left["steps"], right["steps"]), 1):
        if a["digest"] != b["digest"]:
            return i
    return None if left["output"] == right["output"] else "output"


def tensor_digest(t):
    import torch

    h = hashlib.sha256()
    h.update(str((tuple(t.shape), t.dtype)).encode())
    h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


class Probe:
    def __init__(self, mode, task, trace, preload=None):
        self.mode = mode
        self.task = task
        self.trace = trace
        self.preload = preload
        self.prefix = mode == "prefix16"
        self.data = {
            "task": hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest(),
            "mode": mode,
            "steps": [],
            "expected": task["num_inference_steps"],
            "pairs": 0,
            "caches": 0,
        }

    def write(self):
        tmp = self.trace.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        tmp.replace(self.trace)

    def offload(self, module):
        profile = module.profile

        @functools.wraps(profile)
        def configure(pipe, *args, **kw):
            model = pipe.get("transformer")
            if model is not None and type(model).__name__ == "QwenImage21Transformer2DModel":
                import torch

                free = torch.cuda.mem_get_info()[0] // (1 << 20)
                refs = len(self.task.get("image_refs") or ())
                self.data["free_mib"] = free
                budgets = dict(kw.get("budgets") or {})
                if self.mode in ("resident", "prefix16", "budget"):
                    mb = self.preload or budget(free, refs, self.prefix)
                    budgets["transformer"] = mb
                    kw["budgets"] = budgets
                self.data["budget"] = budgets.get("transformer")
                print("WeightStream Qwen21", self.mode, free, budgets, flush=True)
            return profile(pipe, *args, **kw)

        module.profile = configure

    def pipeline(self, module):
        cls = module.Qwen21Pipeline
        generate = cls.generate
        sig = inspect.signature(generate)
        make_cache = module.QwenImage21KVCache

        def original_precision(blocks, *args, **kw):
            # WanGP's PrefixLayer stores the native K/V tensors when quantize=False.
            # MMGP streams each pair alongside its block. No INT8 prefix packing.
            cache = make_cache(blocks, quantize=False, native=False, ram=True, dynamic=False)
            if any(layer.quantize for layer in cache.layer_caches):
                raise RuntimeError("Unexpected prefix precision")
            self.data["caches"] += 1
            return cache

        if self.prefix:
            module.QwenImage21KVCache = original_precision

        @functools.wraps(generate)
        def run(pipe, *args, **kw):
            call = sig.bind(pipe, *args, **kw)
            call.apply_defaults()
            a = call.arguments
            if self.data["steps"] or a["sampling_steps"] != self.data["expected"]:
                raise RuntimeError("Expected a single complete schedule")
            if a["batch_size"] != 1 or a["input_masks"] is not None or a["guide_scale"] <= 1:
                raise RuntimeError("Unsupported generation")
            custom = dict(a["custom_settings"] or {})
            if custom.get("qwen21_kv_cache", "Disabled") != "Disabled":
                raise RuntimeError("Unexpected native cache setting")
            if self.prefix:
                if not pipe.transformer.config.causal_condition:
                    raise RuntimeError("The reference must be timestep independent")
                # Enter WanGP's extraction branch. The factory above supplies unquantized
                # layers rather than the UI default. Fail if that factory is not called.
                custom["qwen21_kv_cache"] = "INT8_RAM"
                a["custom_settings"] = custom
            joint = module.runtime.joint_pass_useful

            def paired(model, tokens, features, predictions=2, **options):
                if model is pipe.transformer and predictions == 2:
                    self.data["pairs"] += 1
                    return True
                return joint(model, tokens, features, predictions, **options)

            if self.mode in ("resident", "prefix16"):
                module.runtime.joint_pass_useful = paired
                a["joint_pass"] = True
            original = a["callback"]
            start = time.perf_counter()
            last = start

            def trace(i, t, *rest, **kwargs):
                nonlocal last
                # Encoder and VAE layers also report nonnegative indices, without latents.
                if t is None and i >= 0:
                    return original(i, t, *rest, **kwargs) if original else None
                if i < 0:
                    last = time.perf_counter()
                else:
                    if i != len(self.data["steps"]):
                        raise RuntimeError("Out-of-order steps")
                    if self.prefix and self.data["caches"] != 2:
                        raise RuntimeError("Expected an unquantized cache per branch")
                    digest = tensor_digest(t)
                    now = time.perf_counter()
                    self.data["steps"].append({"digest": digest, "s": round(now - last, 5)})
                    last = now
                    self.write()
                if original:
                    return original(i, t, *rest, **kwargs)

            a["callback"] = trace
            try:
                output = generate(*call.args, **call.kwargs)
            finally:
                module.runtime.joint_pass_useful = joint
            self.data["output"] = tensor_digest(output)
            self.data["generate_s"] = round(time.perf_counter() - start, 4)
            self.write()
            return output

        cls.generate = run

    def find_spec(self, fullname, path, target=None):
        if fullname not in ("mmgp.offload", "models.qwen21.pipeline"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        execute = spec.loader.exec_module

        def install(mod):
            execute(mod)
            (self.offload if fullname == "mmgp.offload" else self.pipeline)(mod)

        spec.loader.exec_module = install
        return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stock", "native", "budget", "resident", "prefix16"))
    for name in ("app", "task", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--preload", type=int)
    parser.add_argument("--config", type=Path, help="Optional isolated WanGP config folder")
    parser.add_argument(
        "--allow-inexact-prefix",
        action="store_true",
        help="Reproduce the rejected prefix16 experiment, which changed the output",
    )
    args = parser.parse_args()
    config = args.config.resolve() if args.config else None
    app, file, out = (x.resolve() for x in (args.app, args.task, args.output))
    task = json.loads(file.read_text("utf-8-sig"))
    validate(task)
    if args.mode == "prefix16" and not args.allow_inexact_prefix:
        parser.error("prefix16 changed pixels in testing. Use resident for full recomputation.")
    if args.preload is not None and not 100 <= args.preload <= 6144:
        parser.error("Preload outside 100..6144 MiB")
    if args.mode == "native" and not args.preload:
        parser.error("Specify the native WanGP --preload value")
    if args.mode == "stock" and args.preload:
        parser.error("The stock observer uses WanGP defaults")
    out.mkdir(exist_ok=True, parents=True)
    trace = out / "trajectory.json"
    if trace.exists():
        raise FileExistsError(trace)
    probe = Probe(args.mode, task, trace, args.preload)
    os.chdir(app)
    os.environ["_WANGP_LAUNCH_CHILD"] = "initial"
    sys.meta_path.insert(0, probe)
    sys.path.insert(0, str(app))
    sys.argv = ["wgp.py", "--process", str(file), "--output-dir", str(out), "--profile", "4"]
    if config:
        sys.argv.extend(["--config", str(config)])
    if args.mode == "native":
        sys.argv.extend(["--preload", str(args.preload)])
    try:
        runpy.run_path("wgp.py", run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    stats = probe.data
    if "budget" not in stats or not stats.get("output") or len(stats["steps"]) != stats["expected"]:
        raise RuntimeError("Incomplete Qwen Image audit")
    if args.mode in ("resident", "prefix16") and not stats["pairs"]:
        raise RuntimeError("Guidance branch scheduling did not run")
    print("WeightStream Qwen21 complete", args.mode, flush=True)


if __name__ == "__main__":
    main()
