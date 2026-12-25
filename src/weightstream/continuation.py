"""Cooperative pause at a completed Musubi optimizer step, single device only."""

import ast
import hashlib
import inspect
import json
import os
import random
import shutil
import sys
import tempfile
import textwrap
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from . import control

# Source of NetworkTrainer._run_training_loop in the supported Musubi checkout.
LOOP_SHA256 = "f4d6c5d6e35da030958872502aba860331ca337084dccacdc7e7e72c430806f2"


class Paused(BaseException):
    """Unwind without invoking an end-of-training save or another optimizer step."""


def preflight(source_file):
    """Reject incompatible trainers before calibration or a CUDA worker starts."""
    source = source_file.read_text(encoding="utf-8-sig")
    for cls in ast.parse(source).body:
        if isinstance(cls, ast.ClassDef) and cls.name == "NetworkTrainer":
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "_run_training_loop":
                    block = source.splitlines(keepends=True)[fn.lineno - 1 : fn.end_lineno]
                    check_source("".join(block))
                    return
    raise RuntimeError("Cannot locate the supported Musubi training loop")


def check_source(source):
    source = textwrap.dedent(source).strip()
    if hashlib.sha256(source.encode()).hexdigest() != LOOP_SHA256:
        raise RuntimeError(
            "Unsupported Musubi training loop. Use revision f8a1b03 for pause/resume."
        )
    return source


def bridge(source, namespace, controller):
    """Compile the installed function in a private namespace. Never edit site-packages."""
    source = check_source(source)
    changes = {
        "    epoch_to_start = 0": "    epoch_to_start = _ws.epoch",
        "    global_step = 0": "    global_step = _ws.start\n    progress_bar.update(global_step)",
        "    loss_recorder = train_utils.LossRecorder()": "    loss_recorder = train_utils.LossRecorder()\n    _ws.restore_loss(loss_recorder)",
        "        for step, batch in enumerate(train_dataloader):": "        for step, batch in _ws.batches(train_dataloader, epoch):",
        "            if global_step >= args.max_train_steps:": "            _ws.boundary(global_step, epoch, step, loss_recorder, network, save_dtype, metadata)\n"
        "            if global_step >= args.max_train_steps:",
    }
    for anchor, replacement in changes.items():
        if source.count(anchor) != 1:
            raise RuntimeError("Incompatible Musubi cursor anchors")
        source = source.replace(anchor, replacement)
    private = {**namespace, "_ws": controller}
    exec(compile(source, "<weightstream:musubi-loop>", "exec"), private)
    return private["_run_training_loop"]


def data_identity(group):
    """Check original cache order, repeats, bucket map, file sizes and modification times."""
    digest = hashlib.sha256()
    for ds in group.datasets:
        manager = ds.batch_manager
        digest.update(repr((ds.seed, manager.batch_size, manager.bucket_batch_indices)).encode())
        for key, bucket in manager.buckets.items():
            digest.update(repr(key).encode())
            for item in bucket:
                for path in (item.latent_cache_path, item.text_encoder_output_cache_path):
                    p = Path(path).resolve()
                    stat = p.stat()
                    digest.update(json.dumps([str(p), stat.st_size, stat.st_mtime_ns]).encode())
    return digest.hexdigest()


def environment():
    return {
        "python": list(sys.version_info[:2]),
        **{
            package: version(package)
            for package in ("torch", "accelerate", "bitsandbytes", "numpy", "safetensors")
        },
    }


def generators(loader):
    result = {}
    base = getattr(loader, "base_dataloader", loader)
    sampler = getattr(base, "sampler", None)
    batch = getattr(base, "batch_sampler", None)
    for name, obj in [
        ("loader", base),
        ("sampler", sampler),
        ("batch", getattr(batch, "sampler", None)),
        ("sync", loader),
    ]:
        gen = getattr(obj, "synchronized_generator" if name == "sync" else "generator", None)
        if gen is not None:
            result[name] = gen
    return result


def capture(loader):
    import numpy as np
    import torch

    alg, keys, pos, gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(alg, keys.tolist(), int(pos), int(gauss), float(cached)),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all(),
        generators={n: g.get_state() for n, g in generators(loader).items()},
    )


def restore(loader, state):
    import numpy as np
    import torch

    current = generators(loader)
    if (
        current.keys() != state["generators"].keys()
        or len(state["cuda"]) != torch.cuda.device_count()
    ):
        raise ValueError("Generator layout changed")
    for key, gen in current.items():
        gen.set_state(state["generators"][key])
    random.setstate(state["python"])
    alg, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])


class Continuation:
    def __init__(self, cfg, run, segment):
        self.cfg = cfg
        self.root = cfg.work_dir
        self.run = run
        self.segment = segment
        self.request = self.root / f"pause-{run['token']}.json"
        self.start = run["start"]
        self.replay = None
        self.snapshot = None
        self.error = None
        self.target = run["pause_at"]
        self.epoch = 0
        self.skip = 0

    @contextmanager
    def install(self, cls):
        original = cls._run_training_loop
        inherited = "_run_training_loop" not in vars(cls)
        patched = bridge(inspect.getsource(original), original.__globals__, self)

        def run(trainer, *args, **kwargs):
            bound = inspect.signature(original).bind(trainer, *args, **kwargs).arguments
            self.bind(bound)
            return patched(trainer, *args, **kwargs)

        cls._run_training_loop = run
        try:
            yield
        finally:
            if inherited:
                del cls._run_training_loop
            else:
                cls._run_training_loop = original

    def bind(self, bound):
        import torch

        a = self.acc = bound["accelerator"]
        loader = self.loader = bound["train_dataloader"]
        args = bound["args"]
        if (
            a.num_processes != 1
            or args.gradient_accumulation_steps != 1
            or loader.num_workers != 0
            or getattr(loader, "use_stateful_dataloader", False)
            or not len(loader)
        ):
            raise ValueError(
                "Pause requires one process, one update per batch and zero loader workers"
            )
        self.dataset = data_identity(bound["train_dataset_group"])
        self.runtime = environment()
        if self.start:
            folder = control.checkpoint(self.cfg, self.run)
            saved = control.read(folder / "manifest.json")
            if (
                saved["environment"] != self.runtime
                or saved["dataset"] != self.dataset
                or saved["batches"] != len(loader)
            ):
                raise ValueError("Training packages, cached dataset or epoch length changed")
            self.epoch = saved["epoch"]
            self.skip = saved["consumed"]
            if not (
                0 < self.skip <= len(loader) and self.epoch * len(loader) + self.skip == self.start
            ):
                raise ValueError("Invalid training cursor")
            # Musubi has registered its model hooks. Only the LoRA is trainable.
            a.load_state(str(folder), map_location="cpu")
            a.step = saved["accelerator_step"]
            self.replay = torch.load(folder / "replay.pt", map_location="cpu", weights_only=True)
        self.running(self.start)

    def running(self, step):
        control.update(
            self.root, self.run, "running", step, pause_at=self.target, pause_error=self.error
        )

    def restore_loss(self, recorder):
        if self.replay:
            recorder.loss_list = self.replay["loss_list"]
            recorder.loss_total = self.replay["loss_total"]

    def batches(self, loader, epoch):
        if self.replay is not None:
            # DataLoaderShard fetches one batch ahead. Rebuild that exact iterator,
            # including its shuffle and prefetch, without applying any old gradients.
            loader.set_epoch(epoch)
            self.epoch_random = self.replay["epoch_random"]
            restore(loader, self.epoch_random)
            iterator = iter(loader)
            for _ in range(self.skip):
                try:
                    next(iterator)
                except StopIteration as exc:
                    raise ValueError("Short replay epoch") from exc
            restore(loader, self.replay["step_random"])
            self.replay = None
            yield from enumerate(iterator, self.skip)
        else:
            self.epoch_random = capture(loader)
            yield from enumerate(loader)

    def boundary(self, step, epoch, batch, recorder, network, dtype, metadata):
        if step != epoch * len(self.loader) + batch + 1:
            raise RuntimeError("Trainer and loader cursors diverged")
        if self.request.exists():
            # Claim just this command. A replacement arriving during the read
            # is left in the inbox for the next boundary.
            claimed = self.request.with_suffix(".lock")
            try:
                os.replace(self.request, claimed)
                target = control.read(claimed)["at"]
                if type(target) is not int or not 0 <= target < self.cfg.steps:
                    raise ValueError("Invalid pause target")
                self.target = target
                self.error = None
            except (OSError, KeyError, TypeError, ValueError) as exc:
                self.error = str(exc)
            finally:
                claimed.unlink(missing_ok=True)
        if self.target is None or step < self.target or step >= self.cfg.steps:
            self.running(step)
            return
        saved_rng = capture(self.loader)
        try:
            control.update(self.root, self.run, "saving", step)
            self.snapshot = self.write(
                step, epoch, batch, recorder, network, dtype, metadata, saved_rng
            )
            control.update(self.root, self.run, "exiting", step, snapshot=self.snapshot)
        except Exception as exc:
            self.snapshot = None
            self.error = str(exc)
            self.target = None
            print(
                f"Pause failed at step {step}. Training continues. {exc}",
                file=sys.stderr,
                flush=True,
            )
            self.running(step)
            return
        finally:
            restore(self.loader, saved_rng)
        raise Paused()

    def write(self, step, epoch, batch, recorder, network, dtype, metadata, saved_rng):
        import torch

        if self.cfg.signature() != self.run["signature"]:
            raise ValueError("Inputs changed during training")
        root = self.root / "training"
        # Leave space for the remaining ordinary exports even if this pause fails.
        needed = self.cfg.reserve - 320 * (step // self.cfg.save_every)
        if shutil.disk_usage(root).free < needed * 2**20:
            raise OSError(f"Pause needs {needed} MiB including future exports")
        name = f"pause-{step:08d}-{self.run['token']}"
        target = root / name
        # The checkpoint becomes discoverable only after all its files pass verification.
        with tempfile.TemporaryDirectory(dir=root, prefix=".saving-") as tmp:
            staging = Path(tmp) / "checkpoint"
            staging.mkdir()
            self.acc.save_state(str(staging), safe_serialization=True)
            torch.save(
                dict(
                    epoch_random=self.epoch_random,
                    step_random=saved_rng,
                    loss_list=recorder.loss_list,
                    loss_total=recorder.loss_total,
                ),
                staging / "replay.pt",
            )
            model = self.acc.unwrap_model(network)
            meta = {k: str(v) for k, v in metadata.items()}
            meta.update(ss_steps=str(step), ss_epoch=str(epoch + 1))
            model.save_weights(str(staging / "adapter.safetensors"), dtype, meta)
            for path in staging.iterdir():
                with path.open("r+b") as fp:
                    os.fsync(fp.fileno())
            manifest = dict(
                format=1,
                step=step,
                epoch=epoch,
                consumed=batch + 1,
                batches=len(self.loader),
                accelerator_step=self.acc.step,
                dataset=self.dataset,
                environment=self.runtime,
                signature=self.run["signature"],
                files=control.inventory(staging),
            )
            control.publish(staging / "manifest.json", manifest)
            checksum = control.digest(staging / "manifest.json")
            control.verify(staging, checksum, self.run["signature"], step)
            if target.exists():
                raise FileExistsError(target)
            os.rename(staging, target)
        return dict(step=step, name=name, token=self.run["token"], sha256=checksum)
