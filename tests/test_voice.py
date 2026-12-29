import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from weightstream.voice import PromptCache, prompt_key


class VoiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = PromptCache(tmp.name)
        self.params = {
            "source_sha256": "b" * 64,
            "transcript": "Hello!",
            "model": "v1",
            "recipe": "icl",
        }
        self.key = prompt_key(**self.params)

    def test_roundtrip_across_workers(self):
        self.assertIsNone(self.cache.get(self.key))
        self.cache.put(self.key, b"\x00\x01\xff")
        self.assertEqual(PromptCache(self.root).get(self.key), b"\x00\x01\xff")
        self.assertNotIn(b"Hello", next(self.root.iterdir()).read_bytes())

    def test_distinct_inputs(self):
        for k, v in zip(self.params, ["a" * 64, "Hello?", "v2", "vector"]):
            self.assertNotEqual(prompt_key(**{**self.params, k: v}), self.key)
            with self.assertRaises(ValueError):
                prompt_key(**{**self.params, k: ""})

    def test_invalid_key_or_size(self):
        for k in ("../", "a" * 65, "a" * 63, "g" * 64):
            with self.assertRaises(ValueError):
                self.cache.get(k)
        for payload in (b"", b"x" * (4 * 1024 * 1024 + 1)):
            with self.assertRaises(ValueError):
                self.cache.put(self.key, payload)

    def test_damaged_and_swapped(self):
        self.cache.put(self.key, b"abc")
        p = next(self.root.iterdir())
        raw = p.read_bytes()
        for bad in (raw[:-1], raw[:-1] + b"x", raw + b"y", b""):
            p.write_bytes(bad)
            self.assertIsNone(self.cache.get(self.key))
        p.write_bytes(raw)
        other = "a" * 64
        p.rename(self.root / (other + ".wsp"))
        self.assertIsNone(self.cache.get(other))

    def test_interrupted_write(self):
        self.cache.put(self.key, b"first")
        with (
            patch("weightstream.voice.os.replace", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            self.cache.put(self.key, b"second")
        self.assertEqual(self.cache.get(self.key), b"first")
        self.assertEqual(len(list(self.root.iterdir())), 1)
