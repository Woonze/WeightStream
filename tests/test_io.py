import ctypes
import os
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "nt", "Windows unbuffered I/O only")
class DirectIO(unittest.TestCase):
    def setUp(self):
        from weightstream.winread import ALIGN, Reader

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "fixture"
        self.size = ALIGN
        path.write_bytes(b"a" * ALIGN + b"b" * ALIGN)
        self.reader = Reader(path)
        self.addCleanup(self.reader.close)
        self.buf = ctypes.create_string_buffer(2 * ALIGN)
        start = ctypes.addressof(self.buf)
        self.ptr = start + (-start) % ALIGN

    def test_seek_and_read(self):
        for pos, pattern in ((self.size, b"b"), (0, b"a")):
            self.reader.read_into(pos, self.ptr, self.size)
            self.assertEqual(ctypes.string_at(self.ptr, self.size), pattern * self.size)

    def test_alignment_and_eof(self):
        with self.assertRaises(ValueError):
            self.reader.read_into(1, self.ptr, self.size)
        with self.assertRaises(ValueError):
            self.reader.read_into(0, self.ptr + 1, self.size)
        with self.assertRaises(OSError):
            self.reader.read_into(2 * self.size, self.ptr, self.size)
