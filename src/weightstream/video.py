"""Single-process WanGP H3 adapter. Run via python -m weightstream.video."""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
import os
import runpy
import sys
import types
import uuid
from pathlib import Path

# Change only when the table format or computation changes. Early releases
# hashed the package version, including updates unrelated to the video worker.
H3_FORMAT = "h3-adaln-v1"
LEGACY_FORMATS = ("0.3.0", "0.4.0", "0.5.0", "0.6.0")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def publish(path, obj):
    tmp = path.with_suffix("." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def validate(s):
    require(isinstance(s, dict), "Pass one flat WanGP task")
    for field, value in {
        "model_type": "minimax_h3_ref2va",
        "num_inference_steps": 20,
        "sample_solver": "euler",
        "repeat_generation": 1,
        "batch_size": 1,
        "image_prompt_type": "S",
    }.items():
        require(s.get(field) == value, f"Expected {field}={value!r}")
    require(
        s.get("image_start") and s.get("image_refs") and s.get("video_prompt_type") == "I",
        "Use one starting image plus picture references",
    )
    for name in (
        "activated_loras",
        "loras_multipliers",
        "skip_steps_cache_type",
        "custom_sigmas",
        "self_refiner_setting",
        "image_end",
        "image_mask",
        "video_source",
        "video_guide",
        "audio_guide2",
        "audio_guide3",
        "audio_source",
        "replace_voice_method",
        "postprocess_audio",
        "overrides",
        "prompt_enhancer",
    ):
        require(not s.get(name), f"Unsupported option: {name}")
    require(isinstance(s.get("seed"), int) and s["seed"] >= 0, "Use a fixed nonnegative seed")
    if s.get("audio_prompt_type") or s.get("audio_guide"):
        require(s.get("audio_prompt_type") == "AS", "Only the kept soundtrack mode AS is supported")
        wav = s.get("audio_guide")
        require(
            isinstance(wav, str)
            and Path(wav).is_absolute()
            and Path(wav).suffix.lower() == ".wav"
            and Path(wav).is_file(),
            "AS requires one existing absolute WAV path",
        )


def schedule_signature(runtime, task):
    # A fully conditioned soundtrack changes the time roles in H3 packing.
    # Keep silent-task manifests compatible and still verify actual inputs per block.
    return key([runtime, "AS"]) if task.get("audio_prompt_type") == "AS" else runtime


def runtime_signature(fields, task, recorded=None):
    """Keep the original runtime identity for the private conditioning cache."""
    for version in (H3_FORMAT, *LEGACY_FORMATS):
        runtime = key([version, *fields])
        if recorded is None or schedule_signature(runtime, task) == recorded:
            return runtime
    raise ValueError("Model or runtime changed. Record a fresh cache")


def stamp(path):
    """Cheap local identity check. Use only with trusted, immutable model files."""
    path = Path(path).resolve(strict=True)
    st = path.stat()
    return [key(str(path)), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]


def store_tensors(folder, name, tensors):
    from safetensors.torch import save_file

    file = folder / (name + ".safetensors")
    tmp = folder / uuid.uuid4().hex
    save_file(tensors, str(tmp))
    checksum = digest(tmp)
    tmp.replace(file)
    return checksum


def load_tensors(folder, name, checksum):
    from safetensors.torch import load

    blob = (folder / (name + ".safetensors")).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == checksum, "Checksum mismatch: " + name)
    return load(blob)


class Schedule:
    """One AdaLN table in host memory, with an ordered traversal of all blocks."""

    def __init__(self, path, mode, signature, steps=20, blocks=50, stage=False):
        self.folder, self.mode = path, mode
        self.signature = signature
        self.steps, self.blocks = steps, blocks
        self.tick = 0
        self.data = {}
        self.hashes = []
        require(not stage or mode == "replay", "Staging is only valid for replay")
        self.stage = stage
        self.packed = None
        self.staged_steps = 0
        if mode == "record":
            path.mkdir(parents=True, exist_ok=False)
        else:
            require(mode == "replay", "Unknown operation")
            meta = read(path / "manifest.json")
            require(
                meta["signature"] == signature, "Model or runtime changed. Record a fresh cache"
            )
            self.hashes = meta["tables"]
            require(len(self.hashes) == steps, "Incomplete table list")

    def visit(self, index, x):
        import torch

        step, block = divmod(self.tick, self.blocks)
        require(step < self.steps and block == index, "Unexpected block order or extra pass")
        actual = x.detach().contiguous().view(torch.uint8)
        if not block:
            self.packed = None
            self.data.clear()
            if self.mode == "record":
                self.data["input"] = x.detach().contiguous().cpu().clone()
            else:
                self.data = load_tensors(self.folder, str(step), self.hashes[step])
            self.expected = self.data["input"].to(x.device)
            self.matches = torch.ones((), dtype=torch.bool, device=x.device)
        require(
            x.dtype == self.expected.dtype and x.shape == self.expected.shape,
            "AdaLN input layout changed",
        )
        # No device-to-host synchronization per layer. Reject the entire step on any mismatch.
        self.matches.logical_and_((actual == self.expected.view(torch.uint8)).all())
        if block == self.blocks - 1:
            require(self.matches.item(), f"AdaLN input changed at step {step + 1}")
        self.tick += 1
        return step

    def capture(self, i, x, out):
        import torch

        step = self.visit(i, x)
        require(len(out) == 6, "Unexpected projection output")
        self.data[str(i)] = torch.cat(out, dim=-1).detach().cpu().contiguous()
        if i == self.blocks - 1:
            self.hashes.append(store_tensors(self.folder, str(step), self.data))
            print("WeightStream recorded", step + 1, flush=True)

    def replay(self, i, x, hidden):
        step = self.visit(i, x)
        if self.stage and not i:
            self.stage_step(x.device)
        value = self.data[str(i)] if self.packed is None else self.packed[i]
        require(value.shape == (len(x) * 3, 6 * hidden), "Wrong modulation shape")
        if i == self.blocks - 1:
            print("WeightStream verified", step + 1, flush=True)
        return value.to(x.device).chunk(6, dim=-1)

    def stage_step(self, device):
        """One upload for all block outputs. Only the current step is resident."""
        import torch

        values = [self.data[str(i)] for i in range(self.blocks)]
        sample = values[0]
        require(
            all(v.shape == sample.shape and v.dtype == sample.dtype for v in values),
            "Inconsistent block projections",
        )
        needed = sample.numel() * sample.element_size() * self.blocks
        if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < needed + (128 << 20):
            return
        try:
            self.packed = torch.stack(values, dim=0).to(device)
        except torch.cuda.OutOfMemoryError:
            return
        self.staged_steps += 1
        self.data.clear()

    def finish(self):
        require(
            self.tick == self.steps * self.blocks and len(self.hashes) == self.steps,
            "Missing AdaLN calls or incomplete run",
        )
        if self.mode == "record":
            publish(
                self.folder / "manifest.json", {"signature": self.signature, "tables": self.hashes}
            )


def attach(proj, schedule, i):
    if schedule.mode == "record":

        def hook(module, args, outputs):
            schedule.capture(i, args[0], outputs)

        proj.register_forward_hook(hook)
    else:

        def cached(module, x):
            return schedule.replay(i, x, module.hidden)

        del proj.linear
        proj.forward = types.MethodType(cached, proj)


def prompt_key(signature, native):
    kind, dtype, prompt, frames = native
    return key([signature, kind, dtype, prompt, frames.hex()])


def cache_prompts(cls, folder, signature):
    original = cls._encode_prompt

    def encode(pipe, prompt, presentation):
        require(pipe.fixed_prompt is None and not pipe.h3_image, "Unsupported conditioning")
        name = prompt_key(signature(), pipe._prompt_cache_key(prompt, presentation))
        path = folder / (name + ".json")
        if path.is_file():
            meta = read(path)
            require(meta["key"] == name, "Wrong conditioning entry")
            tensors = load_tensors(folder, name, meta["sha256"])
            print("WeightStream conditioning hit", flush=True)
            return tuple(tensors[k].to(pipe.device) for k in ("context", "tags"))
        result = original(pipe, prompt, presentation)
        folder.mkdir(parents=True, exist_ok=True)
        checksum = store_tensors(
            folder,
            name,
            {
                k: v.detach().contiguous().cpu().clone()
                for k, v in zip(("context", "tags"), result, strict=True)
            },
        )
        publish(path, {"key": name, "sha256": checksum})
        print("WeightStream conditioning stored", flush=True)
        return result

    cls._encode_prompt = encode


class Adapter:
    def __init__(self, args):
        self.args = args
        self.schedule = None
        self.models = {}
        self.hooked = False

    def signature(self):
        import torch

        require(
            set(self.models) == {"MiniMaxH3Model", "MiniMaxH3TextEncoder"},
            "WanGP did not load the expected models",
        )
        files = [Path("mmgp/offload.py"), Path("wgp.py")]
        files.extend(sorted(Path("models/minimax_h3").rglob("*.py")))
        cfg = read(Path("wgp_config.json"))
        require(cfg.get("transformer_quantization") == "int8", "Use the INT8 checkpoint")
        fields = [
            self.models,
            [digest(f) for f in files],
            cfg,
            torch.__version__,
            torch.version.cuda,
            torch.cuda.get_device_name(),
        ]
        recorded = None
        if self.args.mode == "replay":
            recorded = read(self.args.cache / "manifest.json")["signature"]
            require(isinstance(recorded, str) and recorded, "Invalid runtime signature")
        return runtime_signature(fields, self.args.task_data, recorded)

    def patch(self, mod):
        if mod.__name__.endswith(".pipeline"):
            cache_prompts(mod.MiniMaxH3Pipeline, self.args.cache / "conditioning", self.signature)
            self.hooked = True
            return
        profile, load = mod.profile, mod.load_model_data

        def track(model, file_path, *args, **kwargs):
            cls = type(model).__name__
            if cls in ("MiniMaxH3Model", "MiniMaxH3TextEncoder"):
                paths = file_path if isinstance(file_path, (list, tuple)) else [file_path]
                require(cls not in self.models, "Extra model load")
                if cls == "MiniMaxH3Model":
                    require(
                        Path(paths[0]).name == "MiniMax-H3-Ref2VA_int8_convrot.safetensors",
                        "Requires full Ref2VA INT8 ConvRot",
                    )
                info = [stamp(p) for p in paths]
                if cls == "MiniMaxH3TextEncoder":
                    info.extend(digest(p) for p in sorted(Path(paths[0]).parent.glob("*.json")))
                self.models[cls] = info
            return load(model, file_path, *args, **kwargs)

        def configure(pipe, *args, **kwargs):
            model = pipe.get("transformer") if isinstance(pipe, dict) else None
            if type(model).__name__ == "MiniMaxH3Model":
                require(
                    self.schedule is None
                    and len(model.blocks) == 50
                    and not model.use_adaln_curves
                    and not model.control_layers,
                    "Unsupported H3 architecture or multiple jobs",
                )
                tables = Schedule(
                    self.args.cache,
                    self.args.mode,
                    schedule_signature(self.signature(), self.args.task_data),
                    stage=self.args.stage_tables,
                )
                self.schedule = tables
                for i, block in enumerate(model.blocks):
                    proj = block.adaln_proj
                    require(
                        proj.expand == 6
                        and proj.linear.in_features == 2688
                        and proj.linear.out_features == 96768,
                        "Wrong projection",
                    )
                    attach(proj, tables, i)
                kwargs["cudaGraphs"] = False
                print("WeightStream H3", self.args.mode, flush=True)
            return profile(pipe, *args, **kwargs)

        mod.profile, mod.load_model_data = configure, track

    def find_spec(self, fullname, path, target=None):
        if fullname != "mmgp.offload" and not (
            self.args.conditioning and fullname.endswith("minimax_h3.pipeline")
        ):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        original = spec.loader.exec_module

        def wrapped(module):
            original(module)
            self.patch(module)

        spec.loader.exec_module = wrapped
        return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "replay"))
    parser.add_argument(
        "--stage-tables",
        action="store_true",
        help="Replay with one packed projection upload per step when VRAM permits",
    )
    for name in ("app", "task", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--conditioning",
        action="store_true",
        help="Cache private prompt and reference embeddings locally",
    )
    args = parser.parse_args()
    if args.stage_tables and args.mode != "replay":
        parser.error("--stage-tables requires replay")
    for field in ("app", "task", "cache", "output"):
        setattr(args, field, getattr(args, field).resolve())
    task = read(args.task)
    validate(task)
    args.task_data = task
    require(not args.output.exists() or not any(args.output.iterdir()), "Use empty output folder")
    require(args.mode != "record" or not args.cache.exists(), "Use a new cache directory")
    args.output.mkdir(exist_ok=True, parents=True)
    os.chdir(args.app)
    # This one-shot CLI is already the worker. WanGP 22.02 otherwise respawns
    # sys.orig_argv and runs completion checks again in a supervisor without a model.
    os.environ["_WANGP_LAUNCH_CHILD"] = "initial"
    adapter = Adapter(args)
    sys.meta_path.insert(0, adapter)
    sys.path.insert(0, str(args.app))
    sys.argv = [
        "wgp.py",
        "--process",
        str(args.task),
        "--output-dir",
        str(args.output),
        "--profile",
        "4",
    ]
    try:
        runpy.run_path("wgp.py", run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    require(adapter.schedule is not None, "WanGP never configured H3")
    require(not args.conditioning or adapter.hooked, "Missing conditioning hook")
    require(len(list(args.output.glob("*.mp4"))) == 1, "Expected one video")
    adapter.schedule.finish()
    if args.stage_tables:
        print("WeightStream staged steps", adapter.schedule.staged_steps, flush=True)
    print("WeightStream H3 complete", flush=True)


if __name__ == "__main__":
    main()
