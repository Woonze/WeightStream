"""Exercise serialization with real tensors without fetching a voice model."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weightstream.qwen_voice import prepare_icl


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "torch and safetensors are optional",
)
class IclTests(unittest.TestCase):
    def test_roundtrip(self):
        import torch

        model = SimpleNamespace(
            device=torch.device("cpu"),
            config=SimpleNamespace(speaker_encoder_config=SimpleNamespace(enc_dim=64)),
        )
        code = torch.arange(80, dtype=torch.int64).reshape(5, 16)
        speaker = torch.arange(64, dtype=torch.bfloat16)
        calls = []

        def encode(ref_audio, ref_text, x_vector_only_mode):
            calls.append((ref_audio, ref_text, x_vector_only_mode))
            return [SimpleNamespace(ref_code=code, ref_spk_embedding=speaker)]

        net = SimpleNamespace(model=model, create_voice_clone_prompt=encode)
        fake = {
            "qwen_tts.inference.qwen3_tts_model": SimpleNamespace(
                VoiceClonePromptItem=SimpleNamespace
            )
        }
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(sys.modules, fake),
            patch("weightstream.qwen_voice.version", return_value="1"),
        ):

            def run(**kwargs):
                return prepare_icl(
                    net,
                    root,
                    "e" * 64,
                    "Sample.",
                    "revision",
                    lambda: "audio",
                    recipe="mono",
                    **kwargs,
                )

            original, hit, size = run()
            self.assertFalse(hit)
            cached, hit, cached_size = run()
            self.assertTrue(hit)
            self.assertEqual(size, cached_size)
            self.assertEqual(calls, [("audio", "Sample.", False)])
            self.assertTrue(torch.equal(cached[0].ref_code, original[0].ref_code))
            self.assertTrue(torch.equal(cached[0].ref_spk_embedding, speaker))
            self.assertTrue(cached[0].icl_mode)
            self.assertFalse(cached[0].x_vector_only_mode)
            self.assertEqual(cached[0].ref_text, "Sample.")
            self.assertFalse(run(refresh=True)[1])
            next(Path(root).glob("*.wsp")).write_bytes(b"partial")
            self.assertFalse(run()[1])
            self.assertEqual(len(calls), 3)
