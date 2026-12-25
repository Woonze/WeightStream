"""Cooperative control plane. No CUDA, PyTorch or trainer imports."""

import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager

REQUIRED = {
    "model.safetensors",
    "optimizer.bin",
    "scheduler.bin",
    "random_states_0.pkl",
    "replay.pt",
    "adapter.safetensors",
}
ACTIVE = {"starting", "running", "saving", "exiting"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, record):
    """Same-volume replace. Each writer owns a unique temporary file."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as f:
            json.dump(record, f, allow_nan=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(10):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.03)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def lock(root, filename="run.lock"):
    """An OS lock released on exit, including an unexpected exit."""
    f = (root / filename).open("a+b")
    try:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Training session already active") from exc
        yield
    finally:
        f.close()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(folder):
    files = {}
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Unexpected or empty state file: {path.name}")
        if path.name != "manifest.json":
            files[path.name] = digest(path)
    if not REQUIRED.issubset(files):
        raise ValueError(
            "Incomplete pause checkpoint: " + ", ".join(sorted(REQUIRED - files.keys()))
        )
    return files


def verify(folder, checksum, signature, step):
    manifest = folder / "manifest.json"
    if folder.is_symlink() or manifest.is_symlink() or digest(manifest) != checksum:
        raise ValueError("Pause manifest changed")
    info = read(manifest)
    if (
        info["format"] != 1
        or info["signature"] != signature
        or info["step"] != step
        or info["files"] != inventory(folder)
    ):
        raise ValueError("Pause state changed or is incompatible")
    return info


def status(cfg):
    root = cfg.work_dir
    record = read(root / "run.json")
    if record["signature"] != cfg.signature():
        raise ValueError("This recipe does not match the run")
    if record["phase"] in ACTIVE:
        try:
            with lock(root), lock(root, "worker.lock"):
                record = read(root / "run.json")
                if record["phase"] in ACTIVE:
                    record["phase"] = "interrupted"
        except RuntimeError:
            pass
    return record


def request(cfg, at=None):
    state = status(cfg)
    if state["phase"] not in ("starting", "running"):
        raise ValueError(f"Cannot request a pause while {state['phase']}")
    if uuid.UUID(hex=state["token"]).hex != state["token"]:
        raise ValueError("Invalid run token")
    if state["step"] >= cfg.steps - 1 or (at is not None and not state["step"] < at < cfg.steps):
        raise ValueError("Choose a future step before the last training step")
    # Unique filenames prevent a late command from pausing another session.
    publish(cfg.work_dir / f"pause-{state['token']}.json", {"at": at or 0})
    return at


def update(root, run, phase, step, **extra):
    record = {**run, "phase": phase, "step": step, **extra}
    publish(root / "run.json", record)
    return record


def checkpoint(cfg, run):
    snap = run["snapshot"]
    name = snap["name"]
    if (
        name != f"pause-{snap['step']:08d}-{snap['token']}"
        or not uuid.UUID(hex=snap["token"]).hex == snap["token"]
    ):
        raise ValueError("Invalid snapshot reference")
    path = cfg.work_dir / "training" / name
    verify(path, snap["sha256"], cfg.signature(), snap["step"])
    return path


def session(cfg, selection, resume, at):
    root = cfg.work_dir
    previous = None
    start = 0
    if resume:
        old = read(root / "run.json")
        if old.get("phase") not in {
            "paused",
            "failed",
            "interrupted",
            "exiting",
            "starting",
            "running",
        }:
            raise ValueError("No paused WeightStream job. Check status first.")
        if not old.get("snapshot") or old["step"] != old["snapshot"]["step"]:
            raise ValueError("There is no complete snapshot at the last recorded step")
        if old["signature"] != cfg.signature() or old["selection"] != selection:
            raise ValueError("Calibration or inputs no longer match the paused run")
        checkpoint(cfg, old)
        previous = old["snapshot"]
        start = old["step"]
    elif (root / "run.json").exists() or (root / "training").exists():
        raise FileExistsError("Run exists. Use resume or a new work directory.")
    if at is not None and not start < at < cfg.steps:
        raise ValueError(f"Pause target must be between {start + 1} and {cfg.steps - 1}")
    token = uuid.uuid4().hex
    segment = "training" if not resume else "training/continue-" + token
    return dict(
        token=token,
        signature=cfg.signature(),
        selection=selection,
        start=start,
        snapshot=previous,
        segment=segment,
        total=cfg.steps,
        pause_at=at,
    )


def run_job(cfg, selection, resume, at, launch):
    root = cfg.work_dir
    with lock(root):
        with lock(root, "worker.lock"):
            run = session(cfg, selection, resume, at)
            update(root, run, "starting", run["start"])
        try:
            result = launch(root / run["segment"], run)
            if result["status"] == "paused":
                if (
                    not run["start"] < result["steps"] < cfg.steps
                    or result["snapshot"]["step"] != result["steps"]
                ):
                    raise ValueError("Invalid pause step")
                run["snapshot"] = result["snapshot"]
                checkpoint(cfg, run)
                update(root, run, "paused", result["steps"])
            elif result["status"] == "ok" and result["steps"] == cfg.steps:
                update(root, run, "completed", cfg.steps)
            else:
                raise ValueError("Incomplete worker result")
            return result
        except BaseException:
            record = read(root / "run.json")
            if record["phase"] != "exiting":
                update(root, run, "failed", record["step"])
            raise
