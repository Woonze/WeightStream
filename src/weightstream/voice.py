"""Atomic, content-addressed storage for local, opt-in TTS conditioning.

Payloads are opaque. The caller must use a data-only codec (e.g. safetensors),
validate decoded tensors and control access to this private directory.
"""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

_MAGIC = b"WSP1"
_HEADER = len(_MAGIC) + 64
_LIMIT = 4 * 1024 * 1024


def prompt_key(*, source_sha256: str, transcript: str, model: str, recipe: str) -> str:
    """Bind the entire input identity, excluding target speech and sampling seed."""
    if not isinstance(source_sha256, str) or not re.fullmatch("[a-f0-9]{64}", source_sha256):
        raise ValueError("Expected lowercase source SHA-256")
    if not all(isinstance(s, str) and s.strip() for s in (transcript, model, recipe)):
        raise ValueError("Missing reference transcript, model revision or encoding recipe")
    data = json.dumps([1, source_sha256, transcript, model, recipe], ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class PromptCache:
    """Bounded single-record reads. A missing or corrupt record is a cache miss."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid cache key")
        return self.directory / (key + ".wsp")

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        try:
            with path.open("rb") as f:
                record = f.read(_HEADER + _LIMIT + 1)
        except FileNotFoundError:
            return None
        if not _HEADER < len(record) <= _HEADER + _LIMIT:
            return None
        payload = record[_HEADER:]
        if record[:_HEADER] != self._header(key, payload):
            return None
        return payload

    @staticmethod
    def _header(key: str, payload: bytes) -> bytes:
        return _MAGIC + bytes.fromhex(key) + hashlib.sha256(payload).digest()

    def put(self, key: str, payload: bytes) -> None:
        path = self._path(key)
        if not isinstance(payload, bytes) or not 0 < len(payload) <= _LIMIT:
            raise ValueError("Expected a non-empty data blob up to 4 MiB")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self.directory, suffix=".wsp.tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self._header(key, payload))
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
