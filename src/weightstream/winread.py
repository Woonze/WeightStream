import ctypes as c
from ctypes import wintypes as w

MB = 2**20
ALIGN = 4096
CHUNK = 32 * MB


def api(name, ret, *args):
    f = getattr(c.WinDLL("kernel32", use_last_error=True), name)
    f.restype = ret
    f.argtypes = list(args)
    return f


open_ro = api(
    "CreateFileW",
    w.HANDLE,
    w.LPCWSTR,
    w.DWORD,
    w.DWORD,
    c.c_void_p,
    w.DWORD,
    w.DWORD,
    w.HANDLE,
)
seek = api("SetFilePointerEx", w.BOOL, w.HANDLE, c.c_longlong, c.c_void_p, w.DWORD)
read = api("ReadFile", w.BOOL, w.HANDLE, c.c_void_p, w.DWORD, c.POINTER(w.DWORD), c.c_void_p)
close = api("CloseHandle", w.BOOL, w.HANDLE)


class Reader:
    """Unbuffered Windows I/O. Use a separate handle per reading thread."""

    def __init__(self, path):
        # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING
        h = open_ro(str(path), 0x80000000, 1, None, 3, 0x20000000, None)
        if h == c.c_void_p(-1).value:
            raise c.WinError(c.get_last_error())
        self.h = h

    def fetch(self, pos, t):
        if t.element_size() != 1 or t.device.type != "cpu" or not t.is_contiguous():
            raise ValueError("Expected a contiguous host byte tensor")
        self.read_into(pos, t.data_ptr(), t.numel())

    def read_into(self, pos, ptr, size):
        if pos < 0 or not ptr or size <= 0 or (pos | ptr | size) % ALIGN:
            raise ValueError("Expected aligned file and buffer offsets and lengths")
        if not seek(self.h, pos, None, 0):
            raise c.WinError(c.get_last_error())
        got = w.DWORD()
        for k in range(0, size, CHUNK):
            n = min(size - k, CHUNK)
            if not read(self.h, ptr + k, n, c.byref(got), None):
                raise c.WinError(c.get_last_error())
            if got.value != n:
                raise OSError((got.value, n, pos))

    def close(self):
        if getattr(self, "h", None):
            close(self.h)
            self.h = None

    __del__ = close
