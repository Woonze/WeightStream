"""Measure real Klein shapes. Only a disposable calibration may change the sampler."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from statistics import mean


def key(width, height):
    return f"{width}x{height}"


def schedule(counts, count):
    """Cover every shape, then fill deficits relative to the number of batches."""
    if not counts or count < len(counts) or min(counts.values()) < 1:
        raise ValueError(f"Need at least {len(counts)} timed steps for bucket coverage")
    common = max(sorted(counts), key=counts.get)
    # Warm up on the common shape. Test the largest early, repeat for steady state.
    order = sorted(counts, key=lambda k: (-k[0] * k[1], k))
    if count >= 2 * len(order):
        order = order * 2
    done = Counter(order)
    total = sum(counts.values())
    while len(order) < count:
        k = max(
            sorted(counts),
            key=lambda x: ((len(order) + 1) * counts[x] - total * done[x], counts[x]),
        )
        order.append(k)
        done[k] += 1
    return [common, *order]


class TrialBatches:
    """Map trial-only requests to complete existing batches in one Musubi image dataset."""

    def __init__(self, source, count):
        self.source = source
        entries = source.bucket_batch_indices
        self.counts = Counter(k for k, _ in entries)
        if source.batch_size != 1 or any(len(k) != 2 for k in self.counts):
            raise ValueError("Coverage needs batch size 1 and ordinary image buckets")
        self.sequence = schedule(self.counts, count)
        self.position = 0
        self.seen = Counter()

    def __len__(self):
        return len(self.source)

    def shuffle(self):
        return self.source.shuffle()

    def __getitem__(self, idx):
        # Accelerate may fetch an extra batch before the stop callback.
        if self.position >= len(self.sequence):
            return self.source[idx]
        target = self.sequence[self.position]
        self.position += 1
        index = self.seen[target] % self.counts[target]
        self.seen[target] += 1
        # A shuffle changes the index ordering. Look up the live batch identity.
        slot = self.source.bucket_batch_indices.index((target, index))
        return self.source[slot]


def breakdown(shapes, times, counts):
    if len(shapes) != len(times):
        raise ValueError("Shape and timing counts differ")
    groups = defaultdict(list)
    for k, t in zip(shapes, times):
        groups[k].append(t)
    if counts and set(groups) != set(counts):
        raise ValueError("Incomplete measured bucket coverage")
    return {
        k: {
            "batch_count": counts.get(k, len(v)),
            "observations": len(v),
            "mean_s": mean(v),
            "max_s": max(v),
        }
        for k, v in sorted(groups.items())
    }


def score(result):
    if not result.get("weighted"):
        return mean(result["seconds"])
    groups = result["buckets"]
    return sum(v["batch_count"] * v["mean_s"] for v in groups.values()) / sum(
        v["batch_count"] for v in groups.values()
    )


class ShapeTrace:
    def __init__(self):
        self.shapes = []
        self.weights = {}
        self.expected = []

    @contextmanager
    def track(self, cls, count, coverage):
        scale = cls.scale_shift_latents

        def observed(trainer, latents):
            h, w = latents.shape[-2:]
            self.shapes.append(key(int(w) * 16, int(h) * 16))
            return scale(trainer, latents)

        change = coverage and count > 0
        if change:
            build = cls._build_dataset
            inherited = "_build_dataset" not in vars(cls)

            def covered(trainer, args):
                group, collator, epoch = build(trainer, args)
                if len(group.datasets) != 1:
                    raise ValueError(
                        "Coverage needs a single dataset. Use natural sampling for multiple datasets."
                    )
                ds = group.datasets[0]
                proxy = TrialBatches(ds.batch_manager, count)
                ds.batch_manager = proxy
                self.weights = {key(*k): v for k, v in proxy.counts.items()}
                self.expected = [key(*k) for k in proxy.sequence]
                return group, collator, epoch

            cls._build_dataset = covered
        cls.scale_shift_latents = observed
        try:
            yield
        finally:
            cls.scale_shift_latents = scale
            if change:
                if inherited:
                    del cls._build_dataset
                else:
                    cls._build_dataset = build

    def current(self, step):
        if len(self.shapes) != step or (
            self.expected and self.expected[step - 1] != self.shapes[-1]
        ):
            raise RuntimeError("Trainer shape trace differs from probe schedule")
        return self.shapes[-1]


def select_offload(blocks, image_tokens):
    """Only alter checkpoint placement between full forwards, before checkpoint capture."""
    if len(blocks) != 24:
        raise ValueError("Unexpected single-block count")
    for block in blocks[:8]:
        block.enable_gradient_checkpointing(image_tokens >= 4096)


def has_large(shapes):
    for label in shapes:
        width, height = map(int, label.split("x"))
        if width * height >= 1024**2:
            return True
    return False
