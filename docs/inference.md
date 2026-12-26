# Lossless BF16 inference on an 8 GiB RTX 4060

A 50-step image took **19m53s with the original read queue** and **11m05s with the corrected queue, complete block cache and adaptive placement** in this series. The output image matched the reference byte for byte in all four trials. The four runs share a single prompt, seed and adapter. Each setup ran once, sequentially, with varying free host memory and filesystem cache state.

[Per-step data](../benchmarks/inference_steps.csv) · [Run summaries](../benchmarks/inference_runs.csv) · [Replay](../benchmarks/analyze_inference.py) · [Cache builder](../src/weightstream/inference.py) · [Other workloads](workloads.md) · [По-русски](inference.ru.md)

## Time by configuration

![Four configurations on one RTX 4060](inference.svg)

## What changed

The end of one aligned span can start on the same 4 KiB sector as the head of the next. The original queue indexed both reads by the absolute starting offset. The second insertion could replace the pending short tail with a full head. A later miss forced a drain and extra reads. The corrected queue indexes each request by its span start and relative offset. Raw and compressed reads use the same convention. A regression test constructs an overlap, checks the bytes returned for both spans and accounts for all scheduled reads.

The second change is optional. The complete cache stores all 32 streamed blocks using the native lossless hot codec. A compressed block is verified against its stored CRC at read time. The model file remains necessary for uncached parameters and verification. Retain the original model and the training cache. The complete cache uses a separate directory and takes **12,315,959,296 bytes** here. Construction and CRC verification took 200.508 s once, outside the per-image times.

## Observations

The original queue row reproduces the old offset-only key in the same local harness as the corrected trials. It is not a timing of the entire 0.1.0 release. The first three runs held host and GPU counts fixed and kept the same partial-cache priority order. The last run selected counts from free memory. All four used cyclic prefetch.

| Queue and placement | CPU double / single | GPU fixed single | Resets, 50 steps | Read MiB/step | Median step | 50 steps | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, partial cache | 2 / 12 | 2 | 400 | 8,752 | 19.947 s | 1043.666 s | 1193.113 s |
| Corrected, partial cache | 2 / 12 | 2 | 0 | 7,804 | 17.782 s | 936.016 s | 993.948 s |
| Corrected, full cache | 2 / 12 | 2 | 0 | 6,460 | 13.009 s | 699.734 s | 768.702 s |
| Corrected, full cache, adaptive | 3 / 16 | 3 | 0 | 4,405 | 10.621 s | 584.014 s | 664.583 s |

Medians cover steps 2–50. Totals include step 1 with a GPU-to-source audit of 112 matrices. Read MiB are scheduled payloads, rounded down per step. The two readers overlap, so their accumulated wait is not elapsed wall time. The first pair isolates the key change in the configuration, with a 10.3% reduction in denoising time. The final row combines several changes. It used a larger host cache and more VRAM. The 1.80× observed wall-time ratio includes differences in startup and VAE load times. It is not a forecast for other devices or a claim about training speed.

## Measurement protocol

- Windows x64, RTX 4060 8 GiB, 16 GiB RAM, SSD, Python 3.11, PyTorch 2.10.0+cu130, Musubi Tuner f8a1b03.
- FLUX.2 Klein Base 9B BF16, rank 32 LoRA at 0.70, Euler, CFG 4, 896 × 1120, batch 1. The same saved prompt embeddings and initial seed were used for each trial.
- Two GPU ring slots per family, four I/O workers, cyclic forward prefetch. The worker applies both classifier-free guidance branches before evicting each streamed block. The independent single-image reference was produced with the same model and adapter before the change.
- Wall time includes worker startup, verification, denoising, per-step state writes, VAE decoding and PNG output. Encoding for a new prompt and one-time cache construction are additional costs.
- The private runner checked exact latent equality and compared the full PNG with the reference. Only numeric telemetry is included. The CSV replay checks timing consistency and recorded equality flags. It cannot independently verify the private images. The runs do not establish improved visual quality.
- The training memory planner and its disk-space budget are unchanged. The local inference runner uses a separate placement policy. The packaged cache builder and traces can be used independently of the private model and prompts.

## Verification

We also ran the distributable render and decode script on the same saved embeddings, seed, adapter and full cache. The automatic policy selected three double and fourteen single blocks in RAM, with three fixed single blocks on the GPU. The [50-step release check](../benchmarks/public_render.csv) summed to 883.886 s for denoising with zero resets. It verified all 112 streamed matrices and reproduced the reference PNG byte for byte. Free memory and concurrent activity changed between trials. This additional check is separate from the four-run series. Its timer excludes initialization, prompt encoding and decoding.

Run the following from the repository root with the package installed.

```text
python benchmarks/analyze_inference.py
python -m unittest discover -s tests -p test_inference_trace.py -v
python -m unittest discover -s tests -p test_adapter_io.py -v
```

The file reader integration tests use Windows and the native compiler. To prepare a complete cache, choose a fresh directory. The builder checks for enough space for the raw spans plus a default reserve of 10 GiB and refuses to replace an existing destination.

```text
weightstream pack-inference MODEL.safetensors NEW_CACHE_DIRECTORY
```

Use the resulting directory as the cache folder for an inference worker using the WeightStream adapter. The directory is tied to the model path, size and modification time. Rebuild if the model changes.

## Run one checkpoint

Use the [pinned environment](setup.md), the source checkout, a CUDA build of PyTorch, Pillow, psutil, Accelerate, safetensors, the Qwen3 tokenizer and your own native BF16 weights. The wheel provides the streaming library and the cache command. The source archive includes the benchmark scripts. Use a new private output directory and run each stage as a separate process. Keep the prompts, embeddings and rendered images private.

Copy [the single-scene example](../examples/one-scene.json) outside the repository. Replace SUBJECT with your trigger. The example uses a public substitute prompt. Point the run folder at a directory containing training/klein-r32-step00001600.safetensors or select another exported step. The loader expects 112 rank-32 pairs with alpha 32. The harness uses 896 × 1120, Euler, CFG 4 and 50 steps.

```powershell
$env:PYTORCH_ALLOC_CONF = 'backend:native,roundup_power2_divisions:16'
$base = '../weights/flux-2-klein-base-9b.safetensors'
$out = '../private/test-01'
$cache = '../private/full-cache'
weightstream pack-inference $base $cache
python benchmarks/compare_klein.py --out $out encode --cases ../private/one-scene.json --qwen ../weights/qwen_3_8b.safetensors
python benchmarks/compare_klein.py --out $out render --run ../private/run --base $base --cache $cache --checkpoint 1600 --strength 0.70
python benchmarks/compare_klein.py --out $out decode --vae ../weights/flux2-vae.safetensors
```

Build the cache only once. If space is tight, omit the pack command and the render flag `--cache`. The worker then uses the run's existing partial cache if present, or reads from the base. Omit `--checkpoint` for the [four-checkpoint panel](panel.md). The panel historically used strength 1.0, which remains the default.

### Placement and safeguards

Each forward pass advances through two independent block rings. The next pass starts at block zero. Inference prefetch therefore wraps forward across the boundary and skips host-cached blocks. The training path retains its forward/backward order. One host unit covers a single block, two cover a double block. The estimate leaves 2,120 MiB free before assigning up to 25 units at an estimated 305 MiB each. Uncompressed reads have first priority. GPU residency is capped at three immutable single blocks, allowing 5,500 MiB plus 144 MiB per additional image for other allocations. These estimates are specific to this workload. They are sampled at startup and cannot predict later contention.

For the fixed trial counts use `--units 16 --gpu-cap 2` with sufficient free VRAM. Lower either setting when memory is tight. The public harness chooses host ranks from the supplied cache and writes latents after the final iteration. The research worker kept host priority fixed across cache comparisons and saved state every iteration. Per-run timings can differ. The public script has no automatic mid-image recovery.
