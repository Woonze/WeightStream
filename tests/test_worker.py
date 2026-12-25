"""Exercise the training callbacks without importing CUDA or a training engine."""

import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from weightstream import worker
from weightstream.planner import Profile


class FakeBar:
    desc = "steps"

    def set_postfix(self, **kw):
        pass


class Progress(unittest.TestCase):
    def simulate(self, matrices=112, loss=0.1, count=2):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        profile = Profile("balanced", 2, 3, 19, 16, 4, True)
        job = {
            "recipe": dict(model="m", dataset="d", vae="v", work_dir="w", steps=4),
            "profile": asdict(profile),
            "count": count,
            "cache": False,
        }
        (root / "job.json").write_text(json.dumps(job))

        copier = SimpleNamespace(source_bytes=0, cache_bytes=0, io_wait_s=0, submit_s=0, resets=0)

        class FakeTrainer:
            def scale_shift_latents(self, latents):
                return latents

        def loop():
            trainer = FakeTrainer()
            bar = FakeBar()
            for bar.n in range(1, 5):
                trainer.scale_shift_latents(SimpleNamespace(shape=(1, 128, 64, 64)))
                copier.cache_bytes += (1000 if bar.n == 1 else 2) * 2**20
                bar.set_postfix(avr_loss=loss)

        cuda = Mock()
        cuda.max_memory_allocated.return_value = 2**20
        cuda.max_memory_reserved.return_value = 2**20
        cuda.memory_reserved.return_value = 2**20
        cuda.memory_allocated.return_value = 2**20
        stubs = {
            "torch": SimpleNamespace(cuda=cuda),
            "tqdm": SimpleNamespace(tqdm=FakeBar),
            "musubi_tuner": SimpleNamespace(
                flux_2_train_network=SimpleNamespace(main=loop, Flux2NetworkTrainer=FakeTrainer)
            ),
            "weightstream.adapter": SimpleNamespace(
                install=lambda *a: [
                    SimpleNamespace(verified=matrices, copier=copier, host_wait_s=0)
                ]
            ),
        }
        before = FakeBar.set_postfix
        with (
            patch.dict(sys.modules, stubs),
            patch.object(sys, "argv", []),
            patch.object(worker.time, "monotonic", side_effect=[5, 7, 10, 14]),
        ):
            try:
                worker.main(root)
            except SystemExit as exc:
                self.assertTrue(count)
                self.assertEqual(exc.code, 0)
        self.assertIs(FakeBar.set_postfix, before)
        return json.loads((root / "result.json").read_text())

    def test_warmup_and_stop(self):
        r = self.simulate()
        self.assertEqual(r["seconds"], [2, 3])
        self.assertEqual(r["matrices"], 112)
        self.assertEqual(r["bucket_peak_mib"], {"1024x1024": 1})
        self.assertEqual(r["mean_stream"]["packed_mib"], 2)

    def test_full(self):
        self.assertEqual(self.simulate(count=0)["seconds"], [2, 3, 4])

    def test_bad_loss(self):
        with self.assertRaisesRegex(RuntimeError, "loss"):
            self.simulate(loss=float("nan"))

    def test_bad_audit(self):
        with self.assertRaisesRegex(RuntimeError, "weight checks"):
            self.simulate(matrices=111)
