"""Resource screening and selection. No training framework import in this module."""

import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .coverage import score

MIB = 1024**2
RESERVE = 4620  # outputs + scratch, assuming rank 32 and ten saves
PACK_BUDGET = 5500  # worst case with raw chunks


@dataclass(frozen=True)
class Hardware:
    system: str
    cpu_threads: int
    ram_mib: int
    available_mib: int
    gpu: str
    vram_mib: int
    free_vram_mib: int
    utilization: int
    disk_free_mib: int
    capability: float


def memory():
    if sys.platform == "win32":
        import ctypes as c

        class Memory(c.Structure):
            _fields_ = [
                ("size", c.c_uint32),
                ("load", c.c_uint32),
                ("total", c.c_uint64),
                ("free", c.c_uint64),
                ("rest", c.c_uint64 * 5),
            ]

        state = Memory()
        state.size = c.sizeof(state)
        if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(state)):
            raise OSError("Cannot query physical memory")
        return state.total // MIB, state.free // MIB
    if sys.platform.startswith("linux"):
        values = {
            k: int(v.strip().split()[0]) // 1024
            for k, v in (
                line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
            )
        }
        return values["MemTotal"], values["MemAvailable"]
    return 0, 0


def detect(directory, gpu=0):
    root = Path(directory).resolve()
    while not root.exists():
        if root == root.parent:
            raise FileNotFoundError(root)
        root = root.parent
    total, available = memory()
    dev = "Unavailable"
    vram = free = busy = cap = 0
    try:
        # Query the driver without initializing CUDA or allocating model memory.
        fields = "name,memory.total,memory.free,utilization.gpu,compute_cap"
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=" + fields,
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        )
        model, a, b, c, d = map(str.strip, line.strip().split(","))
        vram, free, busy, cap = int(a), int(b), int(c), float(d)
        dev = model
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return Hardware(
        platform.system(),
        os.cpu_count() or 1,
        total,
        available,
        dev,
        vram,
        free,
        busy,
        shutil.disk_usage(root).free // MIB,
        cap,
    )


@dataclass(frozen=True)
class Profile:
    name: str
    ring: int
    double: int  # count cached in host RAM
    single: int
    cpu_blocks: int
    workers: int
    dense: bool

    @property
    def units(self):
        return 2 * self.double + self.single


def plan(hw, reserve=RESERVE):
    """Bound the search. These are engineering estimates, not memory guarantees."""
    if hw.system != "Windows":
        raise ValueError("The training adapter currently requires Windows x64")
    if hw.capability < 8.0:
        raise ValueError("Need an NVIDIA GPU with native BF16 and a working nvidia-smi")
    if hw.free_vram_mib < 5700 or hw.utilization >= 35:
        raise ValueError("GPU busy or insufficient free VRAM. Retry on an idle GPU.")
    if hw.available_mib < 4608:
        raise ValueError("Less than 4.5 GiB of available RAM")
    if hw.disk_free_mib < reserve:
        raise ValueError("Not enough free space for the output reserve")
    w = max(1, min(4, hw.cpu_threads // 2))
    choices = []
    if hw.free_vram_mib >= 23552:
        choices.append(Profile("resident", 0, 0, 0, 0, w, False))

    def add(name, ring, off, dense, safety, workers):
        # Exclude both ends of each block group from the CPU cache:
        # the GPU ring already retains them at each change of direction.
        limit = 8 - 2 * ring
        room = max(0, (hw.available_mib - safety) // (304 if dense else 324))
        d = min(limit, room // 7)
        s = min(24 - 2 * ring, room - 2 * d)
        d = min(limit, (room - s) // 2)
        choices.append(Profile(name, ring, d, s, off, workers, dense))

    if hw.free_vram_mib >= 7030:
        add("balanced", 2, 16, True, 3050, w)
        if hw.free_vram_mib < 9100:
            add("shape-guard", 2, 16, True, 3050, w)
        add("compact", 2, 32, True, 3750, w)
        if hw.free_vram_mib >= 9100:
            add("gpu-activations", 2, 0, True, 2700, w)
    add("low-pressure", 1, 32, False, 3900, min(2, w))
    return choices


def choose(trials):
    """Include stalls. The first step is the only one excluded by the worker."""
    good = []
    for t in trials:
        times = t.get("seconds", [])
        if (
            t.get("status") == "ok"
            and len(times) >= 2
            and all(isinstance(s, (float, int)) and math.isfinite(s) and s > 0 for s in times)
        ):
            value = score(t)
            if math.isfinite(value) and value > 0:
                good.append((value, t["name"]))
    if not good:
        raise ValueError("No complete, finite trial. Inspect the individual trial logs.")
    return min(good)[1]
