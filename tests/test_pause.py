import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weightstream import cli, continuation, control, runner


class Pause(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.selection = {"gpu_uuid": "fixture", "profile": "balanced"}
        self.cfg = self.make("split")

    def make(self, name):
        root = self.root / name
        root.mkdir()
        for item in "mvd":
            (root / item).write_text("fixture")
        return runner.Recipe(root / "m", root / "v", root / "d", root, steps=14)

    def start(self, cfg, at=None, resume=False, request=False):
        def launch(folder, run):
            folder.mkdir()
            (folder / "fixture.json").write_text(json.dumps(run))
            if request:
                self.assertEqual(control.status(cfg)["phase"], "starting")
                control.request(cfg, at)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("resume_fixture.py")),
                    str(folder),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return control.read(folder / "fixture-result.json")

        return control.run_job(cfg, self.selection, resume, None if request else at, launch)

    def test_multiple_processes_exact(self):
        reference = self.start(self.make("baseline"))["events"]
        history = []
        for at in (3, 5, 11, 13, None):
            result = self.start(self.cfg, at, resume=bool(history), request=at == 11)
            history.extend(result["events"])
            status = control.status(self.cfg)
            self.assertEqual(status["phase"], "paused" if at else "completed")
            self.assertEqual(status["step"], at or 14)
            if at:
                snapshot = control.checkpoint(self.cfg, status)
                self.assertEqual(
                    float((snapshot / "adapter.safetensors").read_text()), history[-1][4]
                )
        self.assertEqual(history, reference)
        self.assertEqual(len(list((self.cfg.work_dir / "training").glob("pause-*"))), 4)
        with self.assertRaises(ValueError):
            self.start(self.cfg, resume=True)

    def test_immediate_and_retry(self):
        self.assertEqual(self.start(self.cfg, request=True)["steps"], 1)
        with self.assertRaises(ValueError):
            control.request(self.cfg)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            control.run_job(
                self.cfg,
                self.selection,
                True,
                None,
                lambda *args: (_ for _ in ()).throw(RuntimeError("simulated failure")),
            )
        self.assertEqual(self.start(self.cfg, at=2, resume=True)["events"][0][0], 2)

    def test_tamper(self):
        self.start(self.cfg, 3)
        path = control.checkpoint(self.cfg, control.status(self.cfg))
        (path / "optimizer.bin").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.start(self.cfg, resume=True)
        self.assertEqual(control.status(self.cfg)["phase"], "paused")

    def test_changed_recipe_and_profile(self):
        self.start(self.cfg, 4)
        with self.assertRaisesRegex(ValueError, "no longer match"):
            control.session(self.cfg, {}, True, None)
        self.cfg.dataset.write_text("changed")
        with self.assertRaisesRegex(ValueError, "no longer match"):
            self.start(self.cfg, resume=True)

    def test_invalid_target(self):
        for x in (-1, 0, 14, 15):
            with self.assertRaises(ValueError):
                self.start(self.cfg, x)
        self.assertFalse((self.cfg.work_dir / "run.json").exists())

    def test_lock(self):
        with control.lock(self.cfg.work_dir):
            with self.assertRaisesRegex(RuntimeError, "already active"):
                self.start(self.cfg, 4)

    def test_never_overwrite(self):
        self.start(self.cfg, 3)
        with self.assertRaises(FileExistsError):
            self.start(self.cfg, 4)

    def test_save_failure_keeps_training(self):
        run = control.session(self.cfg, self.selection, False, 1)
        obj = continuation.Continuation(self.cfg, run, self.cfg.work_dir / "training")
        obj.loader = [1, 2]
        with (
            patch.object(continuation, "capture", return_value={}),
            patch.object(continuation, "restore"),
            patch.object(obj, "write", side_effect=OSError("disk full")),
        ):
            obj.boundary(1, 0, 0, None, None, None, {})
            obj.boundary(2, 0, 1, None, None, None, {})
        state = control.read(self.cfg.work_dir / "run.json")
        self.assertEqual(state["phase"], "running")
        self.assertEqual(state["step"], 2)
        self.assertIn("disk full", state["pause_error"])

    def test_reject_wrong_loop(self):
        with self.assertRaisesRegex(RuntimeError, "Unsupported"):
            continuation.bridge("def changed(): pass", {}, None)

    def test_changed_cache(self):
        item = SimpleNamespace(
            latent_cache_path=self.cfg.model, text_encoder_output_cache_path=self.cfg.vae
        )
        manager = SimpleNamespace(
            batch_size=1, bucket_batch_indices=[("shape", 0)], buckets={"shape": [item]}
        )
        group = SimpleNamespace(datasets=[SimpleNamespace(batch_manager=manager, seed=10)])
        before = continuation.data_identity(group)
        self.cfg.model.write_bytes(b"replacement")
        self.assertNotEqual(before, continuation.data_identity(group))

    def test_lost_worker(self):
        run = control.session(self.cfg, self.selection, False, None)
        control.update(self.cfg.work_dir, run, "running", 3)
        self.assertEqual(control.status(self.cfg)["phase"], "interrupted")
        with self.assertRaises(ValueError):
            control.request(self.cfg)

    def test_cli_status_pause_resume(self):
        run = control.session(self.cfg, self.selection, False, None)
        root = self.cfg.work_dir
        control.update(root, run, "running", 2)

        def invoke(*args):
            return cli.run(cli.parser().parse_args([*args, "--config", "example.toml"]))

        with (
            control.lock(root),
            patch.object(cli, "read_recipe", return_value=self.cfg),
            redirect_stdout(io.StringIO()) as output,
        ):
            invoke("status", "--json")
            self.assertEqual(json.loads(output.getvalue())["step"], 2)
            invoke("pause", "--at", "7")
            self.assertEqual(control.read(root / f"pause-{run['token']}.json"), {"at": 7})
            with patch.object(cli, "train", return_value={"status": "ok", "steps": 14}) as train:
                invoke("resume", "--pause-at", "9")
                train.assert_called_once_with(self.cfg, resume=True, pause_at=9)

    def test_incomplete_checkpoint(self):
        self.start(self.cfg, 3)
        path = control.checkpoint(self.cfg, control.status(self.cfg))
        (path / "scheduler.bin").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete pause"):
            self.start(self.cfg, resume=True)

    def test_failed_write_leaves_no_snapshot(self):
        run = control.session(self.cfg, self.selection, False, 1)
        folder = self.cfg.work_dir / "training"
        folder.mkdir()
        obj = continuation.Continuation(self.cfg, run, folder)
        obj.loader = [1, 2]

        def fail(path, **kw):
            (Path(path) / "model.safetensors").write_bytes(b"partial")
            raise OSError("write failed")

        obj.acc = SimpleNamespace(save_state=fail)
        with (
            patch.dict(sys.modules, {"torch": SimpleNamespace()}),
            patch.object(
                continuation.shutil, "disk_usage", return_value=SimpleNamespace(free=2**34)
            ),
            patch.object(continuation, "capture", return_value={}),
            patch.object(continuation, "restore") as restore,
        ):
            obj.boundary(1, 0, 0, None, None, None, {})
        restore.assert_called_once_with(obj.loader, {})
        self.assertEqual(list(folder.iterdir()), [])
        self.assertIsNone(obj.snapshot)
        self.assertEqual(control.read(self.cfg.work_dir / "run.json")["phase"], "running")
