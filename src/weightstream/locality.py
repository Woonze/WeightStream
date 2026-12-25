"""Plan storage from the actual forward/backward traversal of both GPU rings."""

from collections import Counter

FAMILIES = {"double": 8, "single": 24}
LEGACY = [("double", i) for i in (2, 0, 6)] + [("single", i) for i in (2, 7, 12, 17, 0, 1, 22)]


def host_blocks(profile, kind):
    """Use exactly the same host layout in the planner and the streaming adapter."""
    n = FAMILIES[kind]
    ring = profile.ring
    keep = getattr(profile, kind)
    usable = n - 2 * ring
    if not ring:
        return frozenset()
    if not 0 <= keep <= usable:
        raise ValueError("Invalid host capacity")
    if kind == "single" and ring == 2 and 16 <= keep <= 20:
        return frozenset(range(2, 22)).difference((2, 7, 12, 17)[: 20 - keep])
    return frozenset(
        ring + j for j in range(usable) if (j + 1) * keep // usable > j * keep // usable
    )


def disk_visits(profile):
    """Steady state. At reversal the ring retains the last B matrices of each family."""
    visits = Counter()
    b = profile.ring
    if b:
        for kind, n in FAMILIES.items():
            hot = host_blocks(profile, kind)
            for traversal in (range(b, n), range(n - b - 1, -1, -1)):
                visits.update((kind, i) for i in traversal if i not in hot)
    return visits


def priorities(profiles):
    """Favor repeat reads in the primary streaming profile, break ties across the rest."""
    loads = [disk_visits(p) for p in profiles if p.ring]
    if not loads:
        return []
    combined = sum(loads, Counter())
    return sorted(combined, key=lambda k: (-loads[0][k], -combined[k], k))


def estimate(profile, packed_ratio, keys):
    """Return idealized read MiB per full step. Excludes padding and extra I/O."""
    packed = set(keys)
    return sum(
        (832 if k[0] == "double" else 416) * count * (packed_ratio if k in packed else 1)
        for k, count in disk_visits(profile).items()
    )
