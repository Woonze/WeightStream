"""Optional local CUDA benchmark. Use one fresh process per stage. See docs/panel.md."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from panel import GUIDANCE as CFG
from panel import SIZE, N, routes, validate_cases
from panel import STEPS

W, H = SIZE


def encode(root, cases, qwen):
    import torch
    from accelerate import cpu_offload
    from musubi_tuner.flux_2 import flux2_utils as fu
    from safetensors.torch import load_file, save_file

    class CudaInputs(torch.nn.Module):
        device = torch.device("cuda:0")
        dtype = torch.bfloat16

        def __init__(self, model):
            super().__init__()
            self.encoder = cpu_offload(
                model.eval(), execution_device=self.device, offload_buffers=False
            )

        def forward(self, **kwargs):
            return self.encoder(**kwargs, logits_to_keep=1)

    with torch.inference_mode():
        info = fu.FLUX2_MODEL_INFO["klein-base-9b"]
        encoder = fu.load_text_embedder(
            info, str(qwen), torch.bfloat16, torch.device("cpu"), state_dict=load_file(qwen)
        )
        encoder.model = CudaInputs(encoder.model)
        texts = [""] + [c["prompt"] for c in cases]
        y = encoder(texts).cpu().contiguous()
        assert list(y.shape) == [len(texts), 512, 12288] and torch.isfinite(y).all()
        save_file({"ctx": y}, root / "text.safetensors", metadata={"prompts": json.dumps(texts)})


def render(root, cases, base, folder, units, *, cache, checkpoint, strength, gpu_cap):
    """Reuse each streamed block across every CFG branch, one sequence per forward."""
    import psutil
    import torch
    from musubi_tuner.flux_2 import flux2_models as models
    from musubi_tuner.flux_2 import flux2_utils as fu
    from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from weightstream.adapter import install
    from weightstream.inference import placement

    steps = (checkpoint,) if checkpoint is not None else STEPS

    torch.set_grad_enabled(False)
    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    with safe_open(root / "text.safetensors", framework="pt") as f:
        assert json.loads(f.metadata()["prompts"]) == [""] + [c["prompt"] for c in cases]
        ctx, txtids = fu.prc_txt(f.get_tensor("ctx").to(dev, dtype))
    noise = torch.cat(
        [
            torch.randn(
                1,
                128,
                H // 16,
                W // 16,
                generator=torch.Generator("cpu").manual_seed(c["seed"]),
                dtype=torch.float32,
            )
            for c in cases
        ]
    ).to(dev, dtype)
    x, xids = fu.prc_img(noise)
    ts = fu.get_schedule(N, x.shape[1], None)
    print("init", x.shape, ctx.shape, txtids.shape, ts[:2], ts[-2:])
    mem = psutil.virtual_memory().available // 1048576
    profile, resident = placement(
        mem, torch.cuda.mem_get_info()[0] // 1048576, len(steps) * len(cases),
        units=units, gpu_cap=gpu_cap,
    )
    if cache is None:
        cache = folder if (folder / "blocks.json").is_file() else None
    elif not all((cache / f).is_file() for f in ("blocks.bin", "blocks.json")):
        raise FileNotFoundError("Expected blocks.bin and blocks.json in --cache")
    print("available MiB", mem, profile, "fixed single blocks", resident)
    audit = install(profile, base.resolve(), cache, inference_resident=resident)
    info = fu.FLUX2_MODEL_INFO["klein-base-9b"]
    model = fu.load_flow_model(dev, info, str(base), "torch", False, torch.device("cpu"), dtype)
    model.requires_grad_(False).eval()
    assert not model.use_guidance_embed
    model.enable_block_swap(
        16, BlockSwapConfig(device=dev, supports_backward=True, h2d_only=True, ring_size=2)
    )
    model.move_to_device_except_swap_blocks(dev)
    model.prepare_block_swap_before_forward()
    for o in audit:
        o.set_forward_only(True)

    layers = {
        "lora_unet_" + name.replace(".", "_"): layer
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear)
        and name.startswith(("double_blocks.", "single_blocks."))
    }
    assert len(layers) == 112, list(layers)[:4]
    weights = {k: [] for k in layers}
    for step in steps:
        sd = load_file(folder / f"training/klein-r32-step{step:08d}.safetensors")
        assert len(sd) == 3 * len(layers)
        for k, layer in layers.items():
            a = sd[k + ".lora_down.weight"]
            b = sd[k + ".lora_up.weight"]
            assert (
                sd[k + ".alpha"].item() == 32
                and a.shape == (32, layer.in_features)
                and b.shape == (layer.out_features, 32)
            )
            weights[k].append((a.to(dev, dtype), b.to(dev, dtype)))
        del sd, a, b
        print("loaded", step, torch.cuda.memory_allocated() // 1048576)
    params = models.AttentionParams.create_attention_params(model.attn_mode, model.split_attn)
    advance = build_step(
        model, layers, weights, xids, ctx, txtids, params, models.timestep_embedding,
        strength=strength,
    )
    m = len(cases)
    states = [x.clone() for _ in steps]
    print("ready")
    for n in range(N):
        begin = time.perf_counter()
        with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
            advance(ts[n], ts[n + 1], states)
        torch.cuda.synchronize()
        snap = [y.cpu() for y in states]
        assert all(torch.isfinite(y).all() for y in snap)
        assert all(
            not torch.equal(snap[i][j], snap[k][j])
            for i in range(len(steps))
            for k in range(i)
            for j in range(m)
        )
        assert sum(o.verified for o in audit) == 112
        print(
            "step",
            n + 1,
            "s",
            round(time.perf_counter() - begin, 3),
            "peak MiB",
            torch.cuda.max_memory_allocated() // 1048576,
            torch.cuda.max_memory_reserved() // 1048576,
            "free",
            psutil.virtual_memory().available // 1048576,
            "verified",
            sum(o.verified for o in audit),
            "cumulative resets",
            sum(o.copier.resets for o in audit),
        )
    save_file(
        {
            str(key): y.transpose(1, 2).reshape(m, 128, H // 16, W // 16).contiguous()
            for key, y in zip(steps, snap)
        },
        root / "latents.safetensors",
    )
    print("OK")


def build_step(model, layers, weights, xids, ctx, txtids, params, embedding, *, strength=1.0):
    """Bind adapters once. The returned Euler step is single-threaded.

    The base .weight may be rebound on each ring turn, so call the live layer
    and add its low-rank projection. The rank and alpha are both 32.
    """
    import torch
    import torch.nn.functional as F

    active = 0
    adapter_count = len(next(iter(weights.values())))
    calls = [0] * adapter_count
    for k, layer in layers.items():

        def adapted(x, original=layer.forward, pairs=weights[k]):
            a, b = pairs[active]
            calls[active] += 1
            return original(x).add_(F.linear(F.linear(x, a), b), alpha=strength)

        layer.forward = adapted
    m = ctx.shape[0] - 1
    count = 2 * m * adapter_count
    pe_x = model.pe_embedder(xids[:1])
    pe_ctx = model.pe_embedder(txtids[:1])
    pe = torch.cat((pe_ctx, pe_x), dim=2)
    dev, dtype = ctx.device, ctx.dtype
    texts = [model.txt_in(y) for y in ctx.split(1)]

    def advance(t, t2, states):
        nonlocal active
        calls[:] = [0] * adapter_count
        tm = torch.full((1,), t, device=dev, dtype=dtype)
        vec = model.time_in(embedding(tm, 256))
        dim = model.double_stream_modulation_img(vec)
        dtm = model.double_stream_modulation_txt(vec)
        sm, _ = model.single_stream_modulation(vec)
        rows = [
            (model.img_in(states[a][j : j + 1]), texts[text].clone())
            for a, j, text in routes(m, adapter_count)
        ]
        for k, block in enumerate(model.double_blocks):
            o = model.offloader_double
            o.wait_for_block(k)
            for i in range(count):
                active = i // (2 * m)
                rows[i] = block(*rows[i], pe_x, pe_ctx, dim, dtm, params)
            o.submit_move_blocks_forward(model.double_blocks, k)
        for i in range(count):
            rows[i] = torch.cat((rows[i][1], rows[i][0]), dim=1)
        for k, block in enumerate(model.single_blocks):
            o = model.offloader_single
            o.wait_for_block(k)
            for i in range(count):
                active = i // (2 * m)
                rows[i] = block(rows[i], pe, sm, params)
            o.submit_move_blocks_forward(model.single_blocks, k)
        assert calls == [2 * m * len(layers)] * adapter_count, calls
        for i in range(0, count, 2):
            u, c = [
                model.final_layer(rows[branch][:, ctx.size(1) :, :], vec) for branch in (i, i + 1)
            ]
            j = i // 2 % m
            states[i // (2 * m)][j : j + 1].add_((t2 - t) * (u + CFG * (c - u)))

    return advance


def decode(root, cases, vae_path):
    import torch
    from musubi_tuner.flux_2 import flux2_utils as fu
    from PIL import Image, ImageStat
    from safetensors.torch import load_file

    out = root / "originals"
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use an empty originals directory")
    latents = load_file(root / "latents.safetensors")
    steps = sorted(map(int, latents))
    assert tuple(steps) == STEPS or (len(steps) == 1 and steps[0] > 0)
    with torch.no_grad():
        vae = fu.load_ae(str(vae_path), torch.bfloat16, torch.device("cpu"))
        vae = vae.to(device="cuda:0", dtype=torch.bfloat16).eval()
        seen = set()
        for step in steps:
            group = latents[str(step)]
            assert len(group) == len(cases)
            for c, x in zip(cases, group):
                pixels = vae.decode(x[None].cuda())
                assert torch.isfinite(pixels).all() and pixels.shape == (1, 3, H, W)
                rgb = (
                    pixels.clamp(-1, 1)
                    .float()
                    .add(1)
                    .mul(127.5)
                    .round()
                    .byte()[0]
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                digest = hashlib.sha256(rgb.tobytes()).digest()
                assert digest not in seen
                seen.add(digest)
                image = Image.fromarray(rgb)
                spread = sum(ImageStat.Stat(image).stddev) / 3
                assert spread > 0
                path = out / f"{c['name']}-{step}.png"
                image.save(path)
                print(c["name"], c["seed"], step, W, H, round(spread, 4))
    print("decoded", len(seen), "peak MiB", torch.cuda.max_memory_allocated() // 1048576)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh private output folder")
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("encode")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--qwen", type=Path, required=True)
    p = sub.add_parser("render")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument(
        "--run",
        type=Path,
        required=True,
        help="WeightStream directory with training/ and optional blocks.json",
    )
    p.add_argument("--units", type=int, choices=range(26))
    p.add_argument("--gpu-cap", type=int, choices=range(4), default=3)
    p.add_argument("--cache", type=Path, help="Separate inference cache directory")
    p.add_argument("--checkpoint", type=int, help="One exported LoRA step instead of the panel")
    p.add_argument("--strength", type=float, default=1.0)
    sub.add_parser("decode").add_argument("--vae", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so validation is active")
    root = args.out.resolve()
    manifest = root / "cases.json"
    cases = json.loads(
        (args.cases if args.stage == "encode" else manifest).read_text(encoding="utf-8")
    )
    validate_cases(cases, allow_single=True)
    if args.stage == "encode":
        root.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(cases, indent=2), encoding="utf-8")
        encode(root, cases, args.qwen)
    elif args.stage == "render":
        if (root / "latents.safetensors").exists():
            parser.error("Latents already exist. Use a fresh output directory")
        if args.checkpoint is not None and args.checkpoint < 1:
            parser.error("Choose a positive checkpoint step")
        if not 0 < args.strength <= 2:
            parser.error("Expected strength in (0, 2]")
        render(root, cases, args.base, args.run, args.units, cache=args.cache,
               checkpoint=args.checkpoint, strength=args.strength, gpu_cap=args.gpu_cap)
    else:
        decode(root, cases, args.vae)


if __name__ == "__main__":
    main()
