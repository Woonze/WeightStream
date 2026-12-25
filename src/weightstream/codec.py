"""Build local C sources into a per-user cache. No binary downloads."""

import ctypes as c
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

UNIT = 8 * 1024**2
NATIVE = Path(__file__).parent / "native"


def home():
    return Path(
        os.environ.get("WEIGHTSTREAM_HOME", Path.home() / ".cache" / "weightstream")
    ).resolve()


def compiler():
    selected = os.environ.get("WEIGHTSTREAM_CC")
    if selected:
        path = shutil.which(selected)
        if not path:
            raise FileNotFoundError("WEIGHTSTREAM_CC is not an executable")
        return path
    for name in ("cl", "clang", "gcc", "tcc", "cc"):
        if path := shutil.which(name):
            return path
    raise FileNotFoundError("Install a C compiler or set WEIGHTSTREAM_CC to its executable path.")


def build(kind):
    if kind not in ("codec", "hot"):
        raise ValueError("Unknown format")
    if platform.machine().lower() not in ("amd64", "x86_64") or sys.byteorder != "little":
        raise RuntimeError("The native codecs currently support x86-64 only")
    src = NATIVE / (kind + ".c")
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    path = home() / sys.platform / key
    path.mkdir(parents=True, exist_ok=True)
    lib = path / (kind + (".dll" if os.name == "nt" else ".so"))
    if lib.exists():
        return lib
    cc = compiler()
    with tempfile.TemporaryDirectory(dir=path) as td:
        dest = Path(td) / lib.name
        shutil.copyfile(src, Path(td) / src.name)
        if Path(cc).stem.lower() == "cl":
            cmd = [
                cc,
                "/nologo",
                "/O2",
                "/std:c11",
                "/LD",
                src.name,
                "/Fe:" + dest.name,
            ]
        else:
            flags = []
            if Path(cc).stem.lower() != "tcc":
                flags.extend(["-O3", "-fno-strict-aliasing"])
                if os.name != "nt":
                    flags.append("-fPIC")
            cmd = [cc, *flags, "-shared", "-o", dest.name, src.name]
        subprocess.run(cmd, cwd=td, check=True)
        if not lib.exists():
            os.replace(dest, lib)
    return lib


@lru_cache
def library(kind):
    dll = c.CDLL(str(build(kind)))
    dll.setup.restype = None
    dll.setup()
    dll.packbf.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
    dll.unpackbf.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_int]
    return dll


def encode(raw, kind="codec"):
    """Return encoded bytes and a raw-fallback flag. Only accept verified results."""
    n = len(raw)
    if n == 0 or n > UNIT or n % 512:
        raise ValueError("Expected 512-byte multiples up to 8 MiB")
    lib = library(kind)
    packed = c.create_string_buffer(n)
    size = lib.packbf(raw, packed, n // 2, n)
    if size <= 0 or size >= n:
        return raw, True
    data = packed.raw[:size]
    if decode(data, n, kind) != raw:
        raise RuntimeError("Codec verification failed")
    return data, False


def decode(data, n, kind="codec"):
    if not 0 < len(data) <= n <= UNIT or n % 512:
        raise ValueError("Invalid input or output size")
    out = c.create_string_buffer(n)
    if library(kind).unpackbf(data, len(data), out, n // 2) != 0:
        raise ValueError("Invalid compressed block")
    return out.raw
