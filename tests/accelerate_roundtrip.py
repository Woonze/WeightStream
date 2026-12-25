"""Optional Accelerate integration check. Use --cuda for AdamW8bit on an idle GPU."""

import hashlib
import os
import random
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weightstream import continuation as c
from weightstream import control
from weightstream.runner import Recipe


def recipe(root):
    return Recipe(root / "model", root / "vae", root / "data", root, steps=14)


def worker(folder, cuda):
    import numpy as np
    import torch
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader

    class Adapter(torch.nn.Linear):
        def save_weights(self, path, dtype, metadata):
            save_file(self.state_dict(), path, metadata=metadata)

    run = control.read(folder / "task.json")
    root = folder.parents[1] if run["start"] else folder.parent
    cfg = recipe(root)
    accelerator = Accelerator(cpu=not cuda, mixed_precision="bf16" if cuda else "no")
    set_seed(727)
    width = 128 if cuda else 1
    model = Adapter(width, width)
    if cuda:
        import bitsandbytes as bnb

        assert accelerator.device.type == "cuda"
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.85)
    loader = DataLoader(torch.arange(5).float().view(-1, 1), batch_size=1, shuffle=True)
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    ctrl = c.Continuation(cfg, run, folder)
    with (
        nullcontext()
        if cuda
        else patch.object(c, "environment", return_value={"torch": str(torch.__version__)})
    ):
        ctrl.bind(
            {
                "train_dataloader": loader,
                "accelerator": accelerator,
                "args": SimpleNamespace(gradient_accumulation_steps=1),
                "train_dataset_group": SimpleNamespace(datasets=[]),
            }
        )
    losses = SimpleNamespace(loss_list=[], loss_total=0.0)
    ctrl.restore_loss(losses)
    step = ctrl.start
    events = []
    try:
        for epoch in range(ctrl.epoch, 3):
            for batch, x in ctrl.batches(loader, epoch):
                with accelerator.accumulate(model):
                    y = torch.randn_like(x) + random.random() + float(np.random.random())
                    loss = (model(x.repeat(1, width)) - y).square().mean()
                    accelerator.backward(loss)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                step += 1
                losses.loss_list.append(loss.item())
                losses.loss_total += loss.item()
                # Inspect live tensors. bitsandbytes wraps quantizer buffers in its disk format.
                state = {i: optimizer.state[p] for i, p in enumerate(model.parameters())}
                if cuda:
                    assert state[0]["state1"].dtype == torch.uint8
                digest = hashlib.sha256()
                for param in model.parameters():
                    digest.update(param.detach().cpu().numpy().tobytes())
                for index in sorted(state):
                    for key, value in sorted(state[index].items()):
                        digest.update(key.encode())
                        digest.update(
                            value.cpu().numpy().tobytes()
                            if torch.is_tensor(value)
                            else repr(value).encode()
                        )
                events.append(
                    [
                        step,
                        x.item(),
                        y.item(),
                        losses.loss_total,
                        digest.hexdigest(),
                        scheduler.get_last_lr(),
                        accelerator.step,
                    ]
                )
                ctrl.boundary(step, epoch, batch, losses, model, None, {})
                if step == cfg.steps:
                    break
    except c.Paused:
        pass
    control.publish(
        folder / "history.json",
        {
            "steps": step,
            "events": events,
            "snapshot": ctrl.snapshot,
            "status": "paused" if ctrl.snapshot else "ok",
        },
    )


def run(root, targets, cuda):
    root.mkdir()
    cfg = recipe(root)
    for path in (cfg.model, cfg.vae, cfg.dataset):
        path.write_text("test")

    def launch(folder, run):
        folder.mkdir()
        control.publish(folder / "task.json", run)
        subprocess.run(
            [sys.executable, __file__, str(folder), *(["--cuda"] if cuda else [])],
            check=True,
            timeout=120,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0") if cuda else "",
                "OMP_NUM_THREADS": "1",
            },
        )
        return control.read(folder / "history.json")

    history = []
    for target in targets:
        result = control.run_job(cfg, {}, bool(history), target, launch)
        assert result["steps"] == (target or cfg.steps), result
        history.extend(result["events"])
    return history


if __name__ == "__main__":
    cuda = "--cuda" in sys.argv
    if cuda:
        sys.argv.remove("--cuda")
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]), cuda)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            uninterrupted = run(Path(tmp) / "continuous", [None], cuda)
            resumed = run(Path(tmp) / "split", [3, 5, 11, 13, None], cuda)
            assert len(resumed) == 14 and resumed == uninterrupted, (resumed, uninterrupted)
            print(
                "14 identical updates across four restarts.",
                "CUDA AdamW8bit" if cuda else "CPU AdamW",
            )
