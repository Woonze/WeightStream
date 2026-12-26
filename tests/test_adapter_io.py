"""Windows CPU integration test for the packaged scheduler, native codecs and file reader."""

import ctypes as c
import importlib
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weightstream.codec import library
from weightstream.storage import read_index, write_cache


class Host:
    """Minimal contiguous CPU byte view for an unbuffered read."""

    device = SimpleNamespace(type="cpu")

    def __init__(self, n, owner=None, ptr=None):
        self.size = n
        if owner is None:
            owner = c.create_string_buffer(n + 4096)
            ptr = (c.addressof(owner) + 4095) // 4096 * 4096
        self.owner = owner
        self.ptr = ptr

    def element_size(self):
        return 1

    def numel(self):
        return self.size

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return True

    def numpy(self):
        return (c.c_ubyte * self.size).from_address(self.ptr)

    def copy_(self, other):
        if self.size != other.size:
            raise ValueError("unmatched raw span")
        c.memmove(self.ptr, other.ptr, self.size)

    def __getitem__(self, key):
        a, b, step = key.indices(self.size)
        if step != 1:
            raise ValueError("Unexpected stride")
        return Host(b - a, self.owner, self.ptr + a)


@unittest.skipUnless(os.name == "nt", "Real Windows file reader")
class ScheduledReads(unittest.TestCase):
    def exercise(self, kind, corrupt=False):
        modules = {
            "torch": SimpleNamespace(),
            "musubi_tuner.flux_2": SimpleNamespace(flux2_models=None, flux2_utils=None),
            "musubi_tuner.modules": SimpleNamespace(
                custom_offloading_utils=SimpleNamespace(
                    _StagedCopier=object, LoRAStreamOffloader=object
                )
            ),
        }
        with patch.dict(sys.modules, modules), tempfile.TemporaryDirectory() as tmp:
            adapter = importlib.import_module("weightstream.adapter")
            root = Path(tmp)
            model = root / "fixture"
            raw = b"\x80\x3b" * 8192 + b"\xff" * 16384
            model.write_bytes(raw)
            regions = [(0, len(raw))]
            with (
                patch("weightstream.storage.UNIT", 16384),
                patch.object(adapter, "UNIT", 16384),
                patch.object(adapter, "aligned", Host),
            ):
                write_cache(model, root, regions, kind)
                q = adapter.PackedAhead.__new__(adapter.PackedAhead)
                q.packed, codec = read_index(model, root, regions, subset=True)
                q.disklib = library(codec)
                q.disk = root / "blocks.bin"
                if corrupt:
                    with q.disk.open("r+b") as f:
                        f.write(b"\xff" * 8)
                q.local = threading.local()
                q.cache_bytes = 0
                q.submit_s = 0
                q.pending = {}
                dest = Host(len(raw))
                with ThreadPoolExecutor(2) as pool:
                    q.workers = pool
                    q.schedule(SimpleNamespace(offset=0, length=len(raw)), 0, dest)
                    _, jobs = q.pending[0, 0]
                    for task in jobs:
                        task.result()
                self.assertEqual(len(jobs), 2)
                self.assertEqual(c.string_at(dest.ptr, len(raw)), raw)
                self.assertEqual(q.cache_bytes, q.disk.stat().st_size)

    def test_hot(self):
        self.exercise("hot")

    def test_codec(self):
        self.exercise("codec")

    def test_crc(self):
        with self.assertRaisesRegex(OSError, "CRC"):
            self.exercise("hot", True)

    def test_adjacent_spans_share_last_sector(self):
        modules = {
            "torch": SimpleNamespace(),
            "musubi_tuner.flux_2": SimpleNamespace(flux2_models=None, flux2_utils=None),
            "musubi_tuner.modules": SimpleNamespace(
                custom_offloading_utils=SimpleNamespace(
                    _StagedCopier=object, LoRAStreamOffloader=object
                )
            ),
        }
        with patch.dict(sys.modules, modules), tempfile.TemporaryDirectory() as tmp:
            adapter = importlib.import_module("weightstream.adapter")
            model = Path(tmp) / "raw"
            chunk = 8192
            stride = 5 * chunk
            length = stride + 4096
            raw = bytes(i % 251 for i in range(stride + length))
            model.write_bytes(raw)
            tail = SimpleNamespace(offset=stride, length=length, cache=None, next=None)
            head = SimpleNamespace(offset=0, length=length, cache=None, next=tail)
            with patch.object(adapter, "CHUNK", chunk), ThreadPoolExecutor(2) as pool:
                q = adapter.Ahead.__new__(adapter.Ahead)
                q.path = model
                q.workers = pool
                q.local = threading.local()
                q.windows = [Host(chunk) for _ in range(4)]
                q.pending = {}
                q.source_bytes = q.io_wait_s = q.submit_s = q.resets = 0
                for span in (head, tail):
                    actual = b"".join(
                        c.string_at(view.ptr, n) for _, n, view in q.chunks(span)
                    )
                    self.assertEqual(actual, raw[span.offset : span.offset + length])
                self.assertEqual(q.resets, 0)
                self.assertEqual(q.source_bytes, length * 2)
                self.assertFalse(q.pending)
                self.assertEqual(len({id(buf) for buf in q.windows}), 4)
