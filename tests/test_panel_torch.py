"""Exercise the same row dispatch and Euler update as the 9B benchmark on a tiny CPU model."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

try:
    import torch
    from torch import nn
except ModuleNotFoundError:
    torch = None


@unittest.skipUnless(torch is not None, "Torch CPU job")
class DispatchTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
        self.addCleanup(sys.path.pop, 0)
        from compare_klein import build_step

        self.reference = build_step

    def execute(self, change_base=False, count=4, strength=1.0, scenes=3):
        left, right = nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)
        layers = {"d": left, "s": right}
        weights = {}
        for n, (name, layer) in enumerate(layers.items(), 1):
            layer.weight = nn.Parameter(n * torch.eye(2), requires_grad=False)
            weights[name] = [
                (torch.tensor([[float(n), 1.0]]), torch.tensor([[float(a + 1)], [-1.0]]))
                for a in range(count)
            ]
        model = SimpleNamespace(
            img_in=nn.Identity(),
            txt_in=nn.Identity(),
            pe_embedder=nn.Identity(),
            time_in=nn.Identity(),
            double_stream_modulation_img=nn.Identity(),
            double_stream_modulation_txt=nn.Identity(),
            single_stream_modulation=lambda x: (x, None),
            double_blocks=[lambda img, txt, *unused: (left(img + txt), txt)],
            single_blocks=[lambda seq, *unused: right(seq)],
            offloader_double=Mock(),
            offloader_single=Mock(),
            final_layer=lambda img, t: img * t,
        )
        ctx = torch.arange(8, dtype=torch.float).view(4, 1, 2)[:scenes + 1]
        states = [torch.arange(6, dtype=torch.float).view(3, 1, 2)[:scenes] + a for a in range(count)]
        ref = [s.clone() for s in states]
        step = self.reference(model, layers, weights, ctx[:scenes], ctx, ctx, None,
                              lambda t, _: t, strength=strength)
        for t in (1.0, 0.5):
            if change_base and t == 0.5:
                left.weight = nn.Parameter(3 * torch.eye(2), requires_grad=False)
            step(t, t - 0.5, states)
            # Independent serial computation. Merge each rank-one update algebraically.
            for a, x in enumerate(ref):
                for j in range(scenes):

                    def predict(txt):
                        y = x[j] + txt
                        for name, layer in layers.items():
                            down, up = weights[name][a]
                            y = y @ (layer.weight + strength * (up @ down)).T
                        return y * t

                    u, c = predict(ctx[0]), predict(ctx[j + 1])
                    x[j] -= 0.5 * (u + 4 * (c - u))
                torch.testing.assert_close(states[a], x, rtol=0, atol=0)
        for loader in (model.offloader_double, model.offloader_single):
            self.assertEqual(loader.wait_for_block.call_count, 2)
            self.assertEqual(loader.submit_move_blocks_forward.call_count, 2)

    def test_paired_cfg_matches_serial_merged_adapters(self):
        self.execute()

    def test_new_ring_weight_visible_after_rebind(self):
        self.execute(change_base=True)

    def test_one_scene_one_scaled_adapter(self):
        self.execute(count=1, strength=0.5, scenes=1)
