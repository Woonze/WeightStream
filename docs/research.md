# What made the training step faster?

For llama.cpp inference see [Qwen4 multi-read results](qwen4.md), [forecast cache](forecast.md) and [the first MoE study](moe.md).

For the newer generation experiments see [inference traces](inference.md) and [additional workloads](workloads.md). The [2,000-update study](panel.md) covers the longer training run.

[Overview](../README.md) · [Raw step times](../benchmarks/steps.csv) · [Read counters](../benchmarks/io.csv) · [Loss trace](../benchmarks/loss.csv)

The question was practical. Could one Windows desktop train a 9B LoRA while keeping the frozen DiT in BF16 and the image buckets at 1024? The first eight steps put a 2,000-step run over ten days by linear extrapolation. The useful clue was how much data the process repeatedly read.

## Same step numbers, two streaming implementations

![A graph of steps 2 to 13. Both runs slow at step 10. The packed stream is faster at all twelve observations.](timings.svg)

The earlier stream kept 2 double and 13 single blocks in RAM. The packed stream kept 3 and 19, added partial disk packing and moved checkpointed activations for the last 16 single blocks to the CPU. Both used two GPU slots per block family.

| Steps 2–13 | Earlier stream | Packed stream |
| --- | ---: | ---: |
| Mean wall time | 41.373 s | 27.329 s |
| Slowest step | 57.092 s | 52.437 s |
| Mean × 2,000 | 22.99 h | 15.18 h |

**1.514× higher step throughput** on this window. Both traces spike at step 10. Dropping that point would flatter the faster run. The available measurements do not establish the cause of the spike.

## Test conditions

- Desktop RTX 4060, 8 GiB VRAM, Core i5-12400F, 16 GiB DDR4, Samsung 870 QVO SATA SSD, Windows WDDM. A large page file was available. No other hardware was tested in this series.
- FLUX.2 [klein] Base 9B, original BF16 tensors. Musubi Tuner, SDPA, gradient checkpointing, LoRA rank and alpha 32, AdamW8bit, learning rate 0.0001, `flux2_shift`, seed 42.
- 80 images, 1024 × 1024 target with aspect buckets, no upscaling, batch 1. Prepared latents and text features. The private images, captions, caches and model files are excluded.
- Historical prototype logs. Each run started fresh. Step 1 is excluded throughout. Production step times are differences between successive progress timestamps rounded to milliseconds. The short trials recorded their own step durations. The packaged worker synchronizes CUDA at the progress callback.

## Experiment log

Each row describes a different run. Times are seconds. Projections exclude setup, warm-up, validation, checkpoint writes and later drift. The two production rows are early observations from longer jobs.

| Run | Change or configuration | n | Mean | Median | Range | Projected 2k |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| baseline | Initial swap configuration under severe memory pressure | 7 | 461.888 | 475.807 | 413.522–486.505 | 256.60 h |
| io1 | File stream, 1 slot, 3 + 8 cached | 4 | 52.205 | 52.115 | 52.008–52.582 | 29.00 h |
| io2check | 2 slots, 2 + 12 cached | 4 | 47.606 | 47.596 | 47.416–47.815 | 26.45 h |
| io3check | Read-ahead, 2 + 13 cached | 4 | 42.635 | 39.852 | 39.509–51.324 | 23.69 h |
| production1 | Earlier stream, steps 2–24 | 23 | 42.831 | 40.714 | 39.198–57.092 | 23.80 h |
| pack1check | Packed disk and RAM, 3 + 16 cached | 5 | 31.956 | 31.285 | 31.062–34.206 | 17.75 h |
| hybridcheck | Partial activation offload, 3 + 17 cached | 4 | 27.062 | 26.941 | 26.832–27.533 | 15.03 h |
| densecheck | Denser RAM format, 3 + 19 cached | 6 | 25.078 | 25.070 | 24.872–25.387 | 13.93 h |
| production2 | Packed stream, steps 2–13 | 12 | 27.329 | 24.987 | 24.814–52.437 | 15.18 h |

The first run diagnoses one overloaded machine. It would be misleading to use it as a general Musubi performance baseline. Several changes landed together, so no single technique can claim the whole gain. Short pilot windows have high variance and selecting their fastest result introduces bias.

## What moved less data?

| Mean per step | Earlier, steps 20–23 | Packed, steps 2–10 | Reduction |
| --- | ---: | ---: | ---: |
| Process reads | 14,400.0 MiB | 6,395.4 MiB | 55.59% |
| Volume reads | 14,530.0 MiB | 6,417.1 MiB | 55.84% |

These counter windows differ from the timing comparison. The first has 4 samples and the second 9. Volume counters include other processes. The drop is consistent with reusing more frozen weights in RAM. It does not isolate cache effects from OS activity or prove a matching speedup on NVMe.

## Fidelity checks

The audited short trials checked **112 streamed matrices** against their original bytes after transfer to CUDA. The maximum difference between reported running losses in the first 13 observations of the two production runs was **0.000028074**. Running averages can hide individual differences. Neither check establishes final adapter equivalence.

The local codec test places all 65,536 possible BF16 words in every lane of an eight-word group against a compressible background. It also checks the raw fallback and deliberately truncated streams. This tests the storage representation, including zeros, infinities and NaN payloads.

## Reproduce the analysis

```console
python benchmarks/summarize.py
python benchmarks/plot.py
python -m unittest discover -s tests -v
```

The first command recomputes the numbers from three CSVs. The second regenerates the SVG above. The data cover the file-streaming path and selected stages leading to the packed design. Historical mode names differ from the adaptive profiles.

### Replication protocol

1. Record OS, GPU, driver, RAM, disk type, Python, torch, Musubi commit and WeightStream version. Keep the machine idle, plugged in and on the same power plan.
2. Choose a redistributable dataset. Freeze its split, captions, caches, seeds, buckets, optimizer and model revision. Record a local manifest.
3. Compare a working upstream configuration against the packaged selection. Include a fit-in-VRAM control when possible. Report OOMs separately.
4. Alternate run order over at least three repeats. Time 30 or more steps after warm-up and retain the slowest steps. Report mean, median, p95, setup time, peak VRAM and read counters. Keep calibration cost separate.
5. On matched checkpoints, compare fixed-prompt, fixed-seed validation grids and held-out losses. Perform blind ratings for identity and visual artifacts before drawing image-quality conclusions.

## Related work

[Musubi Tuner block swap](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/block_swap.md) supplies the streaming abstraction. Its [FLUX.2 guide](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/flux_2.md) describes the model and cache preparation. [DFloat11](https://github.com/LeanModels/DFloat11) and [ZipNN](https://github.com/zipnn/zipnn) explore lossless neural weight compression. [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/blob/main/docs/en/Pipeline_Usage/Quantization.md) documents a related diffusion memory-management approach.

The contribution here is a Windows training integration combining direct reads, bounded read-ahead, two CPU packing formats, a first-pass CUDA audit and local profile calibration. No head-to-head benchmark against those compression projects was performed.
