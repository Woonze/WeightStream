"""Process-local adapter for Musubi's H2D-only offloader (Windows x64)."""

import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch
from musubi_tuner.flux_2 import flux2_models as models
from musubi_tuner.flux_2 import flux2_utils
from musubi_tuner.modules import custom_offloading_utils as off

from .codec import UNIT, library
from .coverage import select_offload
from .inference import forward_order, host_ranks
from .locality import host_blocks
from .storage import header, read_index, spans
from .winread import ALIGN, CHUNK, MB, Reader


def require(condition):
    if not condition:
        raise ValueError("Unsupported block layout or streaming configuration")


def aligned(n, pin=False):
    a = torch.empty(n + ALIGN, dtype=torch.uint8, pin_memory=pin)
    return a.narrow(0, -a.data_ptr() % ALIGN, n)


class Source:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.start, self.header = header(self.path)
        self.raw = torch.from_file(
            str(self.path),
            shared=False,
            size=self.path.stat().st_size,
            dtype=torch.uint8,
        )

    def state(self):
        sd = {}
        for name, meta in self.header.items():
            if name == "__metadata__":
                continue
            require(meta["dtype"] == "BF16")
            i, j = meta["data_offsets"]
            sd[name] = (
                self.raw[self.start + i : self.start + j].view(torch.bfloat16).view(meta["shape"])
            )
        print("MAPPED", len(sd), "BF16 tensors", flush=True)
        return sd


class Queue(off._StagedCopier):
    def __init__(self, device, path):
        super().__init__(device, num_staging=2)
        self.reader = Reader(path)
        self.bufs = [
            torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True)
            if getattr(self, "dense", False)
            else aligned(CHUNK, True)
            for _ in range(2)
        ]
        self.done = [None, None]

    def _ensure_staging(self, nbytes):
        pass

    def fill(self, buf, data):
        buf.copy_(data)

    def cache_in_ram(self, span):
        span.cache = aligned(span.length)
        self.reader.fetch(span.offset, span.cache)

    def chunks(self, src):
        for k in range(0, src.length, CHUNK):
            yield (
                k,
                min(CHUNK, src.length - k),
                None if src.cache is None else src.cache[k : k + CHUNK],
            )

    def _run(self, dst, src, gate_event):
        with torch.cuda.stream(self.copy_stream):
            if gate_event is not None:
                self.copy_stream.wait_event(gate_event)
            require(0 <= src.length - src.skip - dst.numel() < ALIGN)
            for k, size, data in self.chunks(src):
                i = self._rr
                self._rr = 1 - i
                if self.done[i] is not None:
                    self.done[i].synchronize()
                buf = self.bufs[i][:size]
                if data is None:
                    self.reader.fetch(src.offset + k, buf)
                else:
                    self.fill(buf, data)
                a = max(k, src.skip)
                b = min(k + buf.numel(), src.skip + dst.numel())
                if a < b:
                    dst[a - src.skip : b - src.skip].copy_(buf[a - k : b - k], non_blocking=True)
                self.done[i] = self.copy_stream.record_event()
            return self.done[i], (None, None)


class Ahead(Queue):
    """Bounded read-ahead. Only the single copy thread consumes this queue."""

    def __init__(self, device, path):
        super().__init__(device, path)
        self.windows = [aligned(CHUNK) for i in range(4)]
        self.local = threading.local()
        self.path = path
        self.workers = ThreadPoolExecutor(self.io_workers)
        self.pending = {}
        self.source_bytes = self.cache_bytes = self.resets = 0
        self.io_wait_s = self.submit_s = 0.0

    def fetch(self, pos, view):
        if not hasattr(self.local, "r"):
            self.local.r = Reader(self.path)
        self.local.r.fetch(pos, view)

    def schedule(self, span, k, buf):
        size = min(CHUNK, span.length - k)
        self.source_bytes += size
        start = perf_counter()
        part = 4 * MB
        jobs = [
            self.workers.submit(self.fetch, span.offset + k + i, buf[i : min(size, i + part)])
            for i in range(0, size, part)
        ]
        # Aligned spans may share a sector. A short tail and the next full
        # head can have the same file offset but own distinct buffers/futures.
        self.pending[span.offset, k] = (buf, jobs)
        self.submit_s += perf_counter() - start

    def chunks(self, src):
        if src.cache is not None:
            yield from super().chunks(src)
            return
        if (src.offset, 0) not in self.pending:
            if self.pending:
                self.resets += 1
            for _, jobs in self.pending.values():
                for job in jobs:
                    job.result()
            self.pending.clear()
            for j, buf in enumerate(self.windows):
                self.schedule(src, j * CHUNK, buf)
        for k in range(0, src.length, CHUNK):
            buf, jobs = self.pending.pop((src.offset, k))
            start = perf_counter()
            for job in jobs:
                job.result()
            self.io_wait_s += perf_counter() - start
            size = min(CHUNK, src.length - k)
            yield k, size, buf[:size]
            following = k + len(self.windows) * CHUNK
            if following < src.length:
                self.schedule(src, following, buf)
            elif src.next is not None:
                self.schedule(
                    src.next,
                    following - ((src.length + CHUNK - 1) // CHUNK) * CHUNK,
                    buf,
                )


class Span:
    cache = None

    def numel(self):
        return self.length


class FileStream(off.LoRAStreamOffloader):
    host_wait_s = 0.0
    inference_only = False

    def _load(self, rank, slot, ctx="fwd"):
        if self.S:
            # Skip cached blocks while reading ahead. At turn-around the
            # last B slots are already on GPU.
            order = (
                list(range(rank + 1, self.S)) + list(range(self.S - self.B - 1, -1, -1))
                if ctx == "fwd"
                else list(range(rank - 1, -1, -1)) + list(range(self.B, self.S))
            )
            if self.inference_only and ctx == "fwd":
                order = forward_order(rank, self.S)
            span = self.cpu_flat[self.stream_idx[rank]]
            span.next = next(
                (v for v in (self.cpu_flat[self.stream_idx[j]] for j in order) if v.cache is None),
                None,
            )
        super()._load(rank, slot, ctx)

    def wait_for_block(self, block_idx):
        start = perf_counter()
        super().wait_for_block(block_idx)
        self.host_wait_s += perf_counter() - start
        if not self.audit or self._wait_ctx != "fwd" or block_idx in self.checked:
            return
        # Compare actual CUDA tensors under their model names against the
        # safetensors index. This checks layout, order and ring reuse.
        layer = self._blocks[block_idx]
        buf = aligned(CHUNK + 2 * ALIGN)
        with torch.no_grad():
            for name, p in layer.named_parameters():
                if not name.endswith(".weight"):
                    continue
                key = f"{self.block_type}_blocks.{block_idx}.{name}"
                meta = self.file.header[key]
                start, end = meta["data_offsets"]
                require(list(p.shape) == meta["shape"] and p.dtype == torch.bfloat16 and p.is_cuda)
                v = p.detach().view(torch.uint8).flatten()
                require(v.numel() == end - start)
                for k in range(0, v.numel(), CHUNK):
                    pos = self.file.start + start + k
                    skip = pos % ALIGN
                    count = min(v.numel() - k, CHUNK)
                    length = (skip + count + ALIGN - 1) // ALIGN * ALIGN
                    self.audit_reader.fetch(pos - skip, buf[:length])
                    if not torch.equal(v[k : k + count].cpu(), buf[skip : skip + count]):
                        raise ValueError(f"Corrupt CUDA weight {key} offset {k}")
                self.verified += 1
        self.checked.add(block_idx)
        if len(self.checked) == self.num_blocks:
            require(self.verified == (64 if self.block_type == "double" else 48))
            print(
                "VERIFIED CUDA vs file",
                self.block_type,
                self.verified,
                "matrices",
                flush=True,
            )

    def prepare_block_devices_before_forward(self, blocks):
        if not self.cpu_master:
            self.copier = PackedAhead(self.device, self.file.path, self.profile, self.folder)
            if self.inference_only:
                layout = spans(self.file.path)
                packed = {
                    idx for idx in self.stream_idx
                    if str(layout[self.block_type, idx][0]) in self.copier.packed
                }
                capacity = getattr(self.profile, self.block_type)
                hot = host_ranks(self.stream_idx, capacity, packed)
            else:
                hot = host_blocks(self.profile, self.block_type)
            for i, b in enumerate(blocks):
                if not self.is_stream[i]:
                    b.to(self.device)
                    continue
                jobs = self._jobs(i)
                weights = [getattr(m, n) for m, n, _ in jobs]
                require(all(isparam for _, _, isparam in jobs))
                require(
                    all(
                        p.dtype == torch.bfloat16 and p.is_contiguous() and not p.requires_grad
                        for p in weights
                    )
                )
                starts = [p.data_ptr() - self.file.raw.data_ptr() for p in weights]
                beg = min(starts)
                end = max(a + p.numel() * 2 for a, p in zip(starts, weights))
                require(0 < beg < end <= self.file.raw.numel())
                # Adjacent blocks can start at different unaligned offsets. Pad
                # each span to the same size, with a fixed tensor layout on GPU.
                offsets = [a - beg for a in starts]
                count = end - beg
                layout = (offsets, count)
                if self._layout is None:
                    self._layout = layout
                require(layout == self._layout)
                span = Span()
                span.offset = beg // ALIGN * ALIGN
                span.skip = beg - span.offset
                span.length = (count + span.skip + ALIGN - 1) // ALIGN * ALIGN
                require(span.offset + span.length <= self.file.raw.numel())
                for m, n, _ in jobs:
                    setattr(
                        m,
                        n,
                        torch.nn.Parameter(
                            torch.empty(0, dtype=torch.bfloat16), requires_grad=False
                        ),
                    )
                b.to(self.device)
                self._bind(i, weights)
                self.cpu_master[i] = weights
                self.cpu_flat[i] = span
                if self.rank[i] in hot:
                    self.copier.cache_in_ram(span)
            print(
                "DISK STREAM",
                self.block_type,
                "resident",
                len(blocks) - self.S,
                "cache MiB",
                sum(v.length for v in self.cpu_flat.values() if v.cache is not None) // MB,
                "packed MiB",
                getattr(self.copier, "total", 0) // MB,
                flush=True,
            )
        super().prepare_block_devices_before_forward(blocks)


class PackedAhead(Ahead):
    dense = False

    def __init__(self, device, path, profile, folder):
        self.io_workers = profile.workers
        self.dense = profile.dense
        super().__init__(device, path)
        self.packed = {}
        if folder is not None:
            layout = spans(path)
            self.packed, kind = read_index(path, folder, layout.values(), subset=True)
            self.disklib = library(kind)
            self.disk = folder / "blocks.bin"
        self.total = 0
        self.lib = library("codec")
        self.ramlib = self.lib
        if self.dense:
            self.decode_pool = ThreadPoolExecutor(min(3, self.io_workers))
            self.ramlib = library("hot")

    def cache_in_ram(self, span):
        temp = aligned(UNIT)
        packed = aligned(UNIT)
        span.cache = []
        for offset in range(0, span.length, UNIT):
            n = min(UNIT, span.length - offset)
            self.reader.fetch(span.offset + offset, temp[:n])
            size = self.ramlib.packbf(temp.data_ptr(), packed.data_ptr(), n // 2, n)
            if size <= 0 or size >= n:
                buf = temp[:n].clone()
                size = 0
            else:
                buf = packed[:size].clone()
            self.total += buf.numel()
            span.cache.append((size, buf))

    def chunks(self, src):
        if src.cache is None:
            yield from super().chunks(src)
        else:
            for k in range(0, src.length, CHUNK):
                yield (
                    k,
                    min(CHUNK, src.length - k),
                    src.cache[k // UNIT : (k + CHUNK) // UNIT],
                )

    def fill(self, buf, data):
        if not isinstance(data, list):
            return buf.copy_(data)
        start = perf_counter()
        jobs = []
        for i, (size, t) in enumerate(data):
            off = i * UNIT
            n = min(UNIT, buf.numel() - off)
            if not size:
                buf[off : off + n].copy_(t)
            elif self.dense:
                jobs.append(
                    self.decode_pool.submit(
                        self.ramlib.unpackbf,
                        t.data_ptr(),
                        size,
                        buf.data_ptr() + off,
                        n // 2,
                    )
                )
            elif self.lib.unpackbf(t.data_ptr(), size, buf.data_ptr() + off, n // 2) != 0:
                raise ValueError("Bad in-memory BF16 data")
        if self.dense:
            self.submit_s += perf_counter() - start
        results = [j.result() for j in jobs]
        if any(results):
            raise ValueError("Bad dense BF16 cache")

    def decode(self, record, dest):
        pos, length, sz, crc = record
        if not hasattr(self.local, "packed"):
            self.local.packed = Reader(self.disk)
            self.local.scratch = aligned(UNIT)
        tmp = self.local.scratch[:length]
        self.local.packed.fetch(pos, tmp)
        if zlib.crc32(tmp.numpy()) != crc:
            raise OSError("Packed data did not pass CRC check")
        if sz == 0:
            dest.copy_(tmp)
        elif self.disklib.unpackbf(tmp.data_ptr(), sz, dest.data_ptr(), dest.numel() // 2) != 0:
            raise ValueError("Bad disk BF16 data")

    def schedule(self, span, k, buf):
        idx = self.packed.get(str(span.offset))
        if idx is None:
            return super().schedule(span, k, buf)
        require(k % UNIT == 0 and idx["count"] == span.length)
        size = min(CHUNK, span.length - k)
        start = perf_counter()
        parts = idx["parts"][k // UNIT : (k + size + UNIT - 1) // UNIT]
        self.cache_bytes += sum(part[1] for part in parts)
        jobs = [
            self.workers.submit(self.decode, part, buf[i * UNIT : min(size, (i + 1) * UNIT)])
            for i, part in enumerate(parts)
        ]
        self.pending[span.offset, k] = (buf, jobs)
        self.submit_s += perf_counter() - start


def install(profile, model, folder, *, inference_resident=None):
    """Use only inside a dedicated training or inference subprocess."""
    for cls, method in (
        (off.LoRAStreamOffloader, "_load"),
        (off._StagedCopier, "submit"),
        (models.Flux2, "enable_gradient_checkpointing"),
    ):
        if not hasattr(cls, method):
            raise RuntimeError("Incompatible Musubi Tuner revision")
    source = None
    audit = []
    stock = models.Flux2.enable_gradient_checkpointing
    if profile.name == "shape-guard":
        upstream_forward = models.Flux2.forward

        def guarded(self, x, *args, **kwargs):
            if self.training and self.gradient_checkpointing:
                select_offload(self.single_blocks, x.shape[1])
                if x.shape[1] >= 4096:
                    self.offloader_single.large_forwards += 1
            return upstream_forward(self, x, *args, **kwargs)

        models.Flux2.forward = guarded

    def selective(self, activation_cpu_offloading=False):
        require(len(self.single_blocks) == 24 and len(self.double_blocks) == 8)
        stock(self, profile.cpu_blocks == 32)
        if profile.cpu_blocks == 16:
            for block in self.single_blocks[-16:]:
                block.enable_gradient_checkpointing(True)

    def load(**kw):
        nonlocal source
        require(
            not kw["fp8_optimization"]
            and not kw["lora_weights_list"]
            and kw["dit_weight_dtype"] == torch.bfloat16
        )
        require(Path(kw["model_files"]).resolve() == model)
        source = Source(model)
        return source.state()

    def factory(kind, blocks, n, requested, config):
        require(source is not None and config.h2d_only and config.supports_backward)
        require((kind, n) in (("double", 8), ("single", 24)))
        keep = profile.double if kind == "double" else profile.single
        require(0 <= keep <= n - 2 * profile.ring and profile.ring == config.ring_size)
        inference = inference_resident is not None
        fixed = inference_resident if inference and kind == "single" else 0
        require(0 <= fixed <= 3 and keep <= n - fixed)
        obj = FileStream(
            kind,
            blocks,
            n,
            n - fixed,
            not inference,
            config.device,
            ring_size=profile.ring,
            use_pinned_memory=False,
        )
        obj.file = source
        obj.inference_only = inference
        obj.profile = profile
        obj.large_forwards = 0
        obj.folder = folder
        obj.audit = True
        obj.checked = set()
        obj.verified = 0
        obj.audit_reader = Reader(source.path)
        audit.append(obj)
        return obj

    flux2_utils.load_safetensors_with_lora_and_fp8 = load
    models.create_offloader = factory
    models.Flux2.enable_gradient_checkpointing = selective
    return audit
