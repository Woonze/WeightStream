# From 2,000 training steps to a four-checkpoint comparison

[Training trace](../benchmarks/training_2000.csv) · [Denoising times](../benchmarks/panel_timing.csv) · [Output checks](../benchmarks/panel_outputs.csv) · [GPU harness](../benchmarks/compare_klein.py)

## What ran

One continuous WeightStream 0.1.0 job reached all 2,000 optimizer updates on an RTX 4060 with 8 GiB VRAM, 16 GiB system memory and a local SSD. The job trained a rank-32 adapter on BF16 FLUX.2 [klein] Base 9B. We kept four points from the same trajectory for a paired inference test.

| Training resolution | Timed steps | Mean (s) | Median (s) | p95 (s) | Maximum (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 832 × 1248 | 349 | 23.505 | 23.391 | 24.219 | 27.859 |
| 912 × 1136 | 1,350 | 23.495 | 23.398 | 24.140 | 28.547 |
| 1024 × 1024 | 300 | 23.496 | 23.406 | 24.156 | 26.984 |
| **All** | **1,999** | **23.497** | **23.406** | **24.156** | **28.547** |

The 1,999 intervals sum to **46,970.797 seconds** (13 h 02 min 51 s). The first 832 × 1248 update has no preceding timestamp. That row contributes memory and loss observations only. The interval sum excludes startup and work after the final logged step. p95 uses nearest rank. PyTorch reported peaks of **6,091 MiB allocated** and **6,692 MiB reserved**. Other processes and some driver allocations sit outside these counters. The stream counters can overlap, so adding them does not yield elapsed time.

- Windows x64, Python 3.11, PyTorch 2.10.0+cu130, Musubi Tuner f8a1b03.
- Balanced profile, adaptive cache, native allocator with 16 subdivisions, two GPU slots per block family, three double and nineteen single blocks cached on the host. Four I/O workers. The worker checked 112 streamed matrices against the original file on CUDA.
- Batch size 1, rank and alpha 32, AdamW8bit, learning rate 0.0001, seed 42. The resolution counts include 25 passes over 80 examples. Running loss is retained for diagnosis. It cannot determine which checkpoint best preserves a subject.
- The [earlier paired trials](gpu-study.md) tested changes to the runtime. This longer run establishes stability for one configuration. It does not isolate a speedup or establish equal visual quality across training implementations.

## Inference protocol

| Scene | Seed | What to inspect |
| --- | ---: | --- |
| Window portrait | 16821 | Face shape, eyes, hairline, skin and window light |
| Full-length street photo | 50217 | Silhouette against the selected full-length reference, hands, shoes and scale |
| Evening snapshot | 73409 | Recognizability with a new hairstyle and expression, grip on a cup, flash and background |

The same three text embeddings and one empty negative embedding were shared by steps **800, 1200, 1600 and 2000**. Each scene started from a CPU-seeded FP32 noise tensor cast once to BF16 and cloned across checkpoints. Resolution was 896 × 1120, Euler with the Musubi length-dependent schedule, 50 iterations, CFG 4.0, adapter strength 1.0. We used the Qwen3 8B text encoder, the original BF16 base and the FLUX.2 VAE. Samples received no retouching, upscaling or face replacement.

Each block is streamed once for the 24 branches in an iteration. One branch runs at a time. Both branches of a CFG pair use the same adapter. The harness checks 112 down/up pairs per checkpoint, rank and alpha, per-adapter projection calls, finite latent values, pairwise nonidentical states within each scene, finite decoder output, image dimensions and distinct pixel buffers. The matrix count in the timing file is cumulative first-pass coverage. Pixel spread is the mean population standard deviation of the three 8-bit channels. It catches blank frames. It has no role in the visual ranking.

## Results of the paired comparison

**Step 1600 was the first choice in all three scenes.** One AI reviewer inspected randomly shuffled, lettered panels and all twelve original images against a frontal portrait and a full-length reference. The reviewer recorded the order of preference before revealing the checkpoint labels. The `order` column in the CSV is the **display slot** (1 = A), independent of preference.

| Scene | Preference, first to last | Why the first choice stood out | Trade-off |
| --- | --- | --- | --- |
| Window portrait | 1600, 2000, 1200, 800 | Eye shape, jawline and restrained smile were the closest match. | 2000 had a more casual lean toward the camera. All four showed unusually tidy hair and strong brows. |
| Full length | 1600, 800, 2000, 1200 | The waist, hip width and apparent leg length were most consistent with the reference. | 1600 looked posed. 800 turned more naturally. 2000 was slimmer and 1200 exaggerated the hip shift. |
| Evening | 1600, 2000, 800, 1200 | A convincing smile and a legible grip on the entire cup under direct flash. | 1600 faced the camera more than requested. 800 followed the turn better but lost part of a strap. 2000 cropped the cup. |

These are subjective selections from one seed per scene. They support trying 1600 first on this subject. They cannot establish general superiority, prove overfitting at 2000, or evaluate video consistency. No automated identity or aesthetics scores were used.

All **12 distinct outputs** passed the numeric checks. Joint denoising took **4,650.536 s** (1 h 17 min 31 s). The first iteration took 142.126 s including the source audit. The remaining 49 averaged 92.008 s per iteration **for the entire panel**, with a median of 90.825 s and p95 of 106.368 s. Peak denoiser memory was 5,731 MiB allocated and 6,954 MiB reserved. VAE decoding in a separate process peaked at 2,279 MiB allocated. These iteration times exclude model loading, text encoding, VAE decoding and visual review.

## Replay the checks

From the repository root, the following commands validate the published tables on CPU.

```sh
python benchmarks/analyze_run.py
python -m unittest discover -s tests -p test_full_run.py -v
```

With PyTorch installed, run `python -m unittest discover -s tests -p test_panel_torch.py -v`. The two tiny CPU fixtures compare the actual panel update to individually merged rank-one layers, including a base weight rebound between iterations. Exact equality here applies to the fixture. The full model uses BF16 and a separate low-rank projection. No bitwise equivalence claim is made for different kernels, hardware or inference engines.

## Repeat with your own checkpoints

Use a separate Windows checkout with the [pinned training environment](setup.md), Pillow, psutil, Qwen3 8B tokenizer files, a FLUX.2 VAE and your own four rank-32 checkpoints in `training/klein-r32-step00000800.safetensors` through `training/klein-r32-step00002000.safetensors` at the four steps above. Close training or pause first. The harness is specific to this architecture, checkpoint layout and comparison protocol.

Copy [the three example prompts](../examples/scenes.json) outside the repository. Replace `SUBJECT` with your own trigger, keeping each scene fixed across all checkpoints. Run each stage in a fresh Python process to release the previous model. The commands below assume the indicated paths exist and that `$out` is new. All outputs, including embeddings and a copy of the prompts, stay in that private folder.

```powershell
$env:PYTORCH_ALLOC_CONF = 'backend:native,roundup_power2_divisions:16'
$out = '../private/panel'
python benchmarks/compare_klein.py --out $out encode --cases ../private/scenes.json --qwen ../weights/qwen_3_8b.safetensors
python benchmarks/compare_klein.py --out $out render --run ../private/run --base ../weights/flux-2-klein-base-9b.safetensors --units 14
python benchmarks/compare_klein.py --out $out decode --vae ../weights/flux2-vae.safetensors
```

The measured inference profile cached two double and ten single blocks (14 units). Omit `--units` to size the cache from available memory. The subprocess installs WeightStream hooks, uses forward-only scheduling and never updates training weights. The local capture additionally saved intermediate latents after each iteration for recovery. The public harness omits those writes. Its prompts are public substitutes. The private dataset, original prompts, references, adapters and images are excluded, so the public files let readers audit arithmetic and repeat the design with their own data. They cannot reconstruct or independently judge the private images. CI validates the captured data and CPU fixtures. It does not train or render a 9B model.
