"""A tiny deterministic stand-in for the GPU worker, launched in separate processes."""

import ast
import hashlib
import inspect
import json
import random
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weightstream import continuation as c
from weightstream.runner import Recipe


class Stream(random.Random):
    def get_state(self):
        return self.getstate()

    def set_state(self, value):
        self.setstate(value)


cpu, device = Stream(101), Stream(202)


class Loader:
    num_workers = 0

    def __init__(self):
        self.iteration = 0
        self.generator = Stream(303)

    def __len__(self):
        return 5

    def set_epoch(self, epoch):
        self.iteration = epoch

    def __iter__(self):
        order = list(range(5))
        self.generator.shuffle(order)
        cpu.random()
        # Match the prepared loader's one-batch lookahead.
        pending = None
        for index in order:
            current = self.iteration * 5 + index + self.generator.random()
            if pending is not None:
                yield pending
            pending = current
        yield pending
        self.iteration += 1


class Engine:
    num_processes = 1
    step = 0
    value = 0.1
    momentum = 0.0
    scheduler = 0

    def unwrap_model(self, model):
        return model

    def save_state(self, folder, safe_serialization):
        for name, value in (
            ("model.safetensors", self.value),
            ("optimizer.bin", self.momentum),
            ("scheduler.bin", self.scheduler),
            ("random_states_0.pkl", self.step),
        ):
            (Path(folder) / name).write_text(json.dumps(value))

    def load_state(self, folder, map_location):
        def read(name):
            return json.loads((Path(folder) / name).read_text())

        self.value = read("model.safetensors")
        self.momentum = read("optimizer.bin")
        self.scheduler = read("scheduler.bin")

    def save_weights(self, path, dtype, meta):
        Path(path).write_text(str(self.value))


class Loss:
    def __init__(self):
        self.loss_list = []
        self.loss_total = 0.0


train_utils = SimpleNamespace(LossRecorder=Loss)


class Trainer:
    def _run_training_loop(self, args, accelerator, train_dataloader, train_dataset_group, network):
        progress_bar = SimpleNamespace(update=lambda _: None)
        save_dtype = None
        metadata = {}
        # These locals are also used by the installed loop bridge.
        assert progress_bar and save_dtype is None and not metadata
        epoch_to_start = 0
        global_step = 0
        loss_recorder = train_utils.LossRecorder()
        for epoch in range(epoch_to_start, 3):
            for step, batch in enumerate(train_dataloader):
                noise = cpu.random() + random.random() + device.random()
                accelerator.scheduler += 1
                accelerator.momentum = 0.9 * accelerator.momentum + (
                    noise + batch - accelerator.value
                )
                accelerator.value += accelerator.momentum / (10 + accelerator.scheduler)
                accelerator.step += 1
                loss_recorder.loss_list.append(accelerator.value)
                loss_recorder.loss_total += accelerator.value
                global_step += 1
                self.events.append(
                    [
                        global_step,
                        epoch,
                        batch,
                        noise,
                        accelerator.value,
                        accelerator.momentum,
                        accelerator.scheduler,
                        accelerator.step,
                        loss_recorder.loss_total,
                    ]
                )
                if global_step >= args.max_train_steps:
                    break


def main(folder):
    run = json.loads((folder / "fixture.json").read_text())
    root = folder.parents[1] if run["start"] else folder.parent
    cfg = Recipe(root / "m", root / "v", root / "d", root, steps=14)
    rng = SimpleNamespace(
        get_state=lambda: ("fixture", SimpleNamespace(tolist=lambda: [1]), 0, 0, 0.0),
        set_state=lambda value: None,
    )
    np = SimpleNamespace(random=rng, asarray=lambda a, dtype: a, uint32=int)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            get_rng_state_all=lambda: [device.getstate()],
            set_rng_state_all=lambda states: device.setstate(states[0]),
            device_count=lambda: 1,
        ),
        get_rng_state=cpu.getstate,
        set_rng_state=cpu.setstate,
        save=lambda obj, path: path.write_text(repr(obj)),
        load=lambda path, **kw: ast.literal_eval(path.read_text()),
    )
    src = textwrap.dedent(inspect.getsource(Trainer._run_training_loop)).strip()
    trainer = Trainer()
    trainer.events = []
    controller = c.Continuation(cfg, run, folder)
    engine = Engine()
    args = SimpleNamespace(gradient_accumulation_steps=1, max_train_steps=14)
    random.seed(404)
    with (
        patch.dict(sys.modules, {"torch": torch, "numpy": np}),
        patch.object(c, "LOOP_SHA256", hashlib.sha256(src.encode()).hexdigest()),
        patch.object(c, "environment", return_value={"test": "fixture"}),
        patch.object(c.shutil, "disk_usage", return_value=SimpleNamespace(free=2**34)),
        controller.install(Trainer),
    ):
        try:
            trainer._run_training_loop(args, engine, Loader(), SimpleNamespace(datasets=[]), engine)
        except c.Paused:
            pass
    (folder / "fixture-result.json").write_text(
        json.dumps(
            {
                "status": "paused" if controller.snapshot else "ok",
                "snapshot": controller.snapshot,
                "steps": trainer.events[-1][0],
                "events": trainer.events,
            }
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
