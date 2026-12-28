"""Pure admission control for a shared GPU. No process management or quality changes."""

from dataclasses import dataclass, replace
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class Snapshot:
    vram: int
    ram: int
    commit: int
    system_disk: int
    work_disk: int
    utilization: int
    occupied: tuple[str, ...] = ()


@dataclass(frozen=True)
class Demand:
    """Minimum available capacity before starting a job, in MiB."""

    vram: int
    ram: int
    commit: int
    work_disk: int
    system_disk: int = 384


def hold(snapshot: Snapshot | None, demand: Demand) -> str:
    """Fail closed on unavailable telemetry. Empty string admits one job."""
    if snapshot is None or not 0 <= snapshot.utilization <= 100:
        return "telemetry"
    if snapshot.occupied:
        return "external"
    if snapshot.utilization >= 65:
        return "gpu_busy"
    for field in ("system_disk", "work_disk", "commit", "ram", "vram"):
        needed = getattr(demand, field)
        if not isfinite(needed) or needed < 0:
            raise ValueError(f"Negative demand: {field}")
        if not isfinite(getattr(snapshot, field)):
            return "telemetry"
        if getattr(snapshot, field) < needed:
            return field
    return ""


def select(ready, previous=None):
    """Select from dependency-ready jobs by priority, affinity, then submission order.

    Each entry is (priority, profile, job_id). The caller bounds affinity with
    a maximum streak and owns the exclusive lease. No job is modified here.
    """
    best = max(ready, key=lambda row: (row[0], row[1] == previous), default=None)
    return best[2] if best else None


@dataclass(frozen=True)
class Usage:
    """Observed increases since admission, in MiB. Includes other system activity."""

    profile: str
    seconds: float
    vram: int
    commit: int
    work_disk: int


def forecast(profile: str, minimum: Demand, history):
    """Use only the last eight successful, matching runs supplied by the caller.

    A single outlier can reflect another application starting mid-run. Two
    matching observations are required to raise a floor. Never lower one.
    """
    rows = [r for r in history if r.profile == profile][-8:]
    if not rows:
        return minimum, None
    for row in rows:
        values = (row.seconds, row.vram, row.commit, row.work_disk)
        if not all(isfinite(x) and x >= 0 for x in values) or row.seconds == 0:
            raise ValueError("Invalid history sample")
    eta = median(row.seconds for row in rows)
    if len(rows) < 2:
        return minimum, eta
    floors = {}
    for name in ("vram", "commit", "work_disk"):
        observed = sorted(getattr(r, name) for r in rows)[-2]
        floors[name] = max(observed, getattr(minimum, name))
    return replace(minimum, **floors), eta
