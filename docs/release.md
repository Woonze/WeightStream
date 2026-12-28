# WeightStream 0.6.0

[Qwen4 setup and evidence](qwen4.md) · [Описание на русском](qwen4.ru.md) · [11 launches and 23 requests](../benchmarks/qwen4_runs.json)

The optional `--multi` build adds bounded, router-confirmed Win32 reads to the forecast adapter for llama.cpp b13735. Use `WS_ASYNC=3` to enable it and `WS_DEPTH` to select 1–24 requests. Mode 2 keeps the original single-read path. Existing build modes are unchanged.

On one 8 GiB RTX 4060, Qwen4 delivered 10.341 tokens/s across two repeats, compared with 10.029 on 0.5.0 and 3.557 on tuned stock. The first comparison favored 0.5.0. Eight visible scripts and four JSON controls matched stock byte for byte. Separate verification compared 12,516 host hits and 13,845 staged reads without errors. The source archive includes a Windows regression test and an offline audit. See the [limits and negative results](qwen4.md#other-trials) before interpreting the speedup.

# WeightStream 0.5.0

[Forecast setup and study](forecast.md) · [По-русски](forecast.ru.md) · [New measurements](../benchmarks/forecast_runs.json)

The opt-in `--forecast` adapter ranks evicted weights using recency and decayed frequency. It can start a confirmed read in parallel with evictions and release cold pages in a Windows GGUF mapping. Two completed pairs averaged 7.192 decode tokens/s versus 2.973 on tuned stock and 5.517 in v0.4. The matched visible responses and JSON checks were identical. Read-ahead alone had a much smaller effect. The previous adapter remains the default when building without `--forecast`.

# WeightStream 0.4.0

[Qwen setup and measurements](moe.md) · [По-русски](moe.ru.md) · [Complete ledger](../benchmarks/moe_runs.json)

The new `weightstream-llama` source adapter adds an opt-in host tier for evicted experts in llama.cpp b13735. On a single 8 GiB RTX 4060, two writing requests averaged 5.517 tokens/s versus 2.973 with the previous tuned configuration. Both visible outputs and a JSON extraction check matched. The configurations differ in GPU cache size and loading mode. The measurements include 25 launches, two startup failures, 43,595 verified hits across three check runs and negative results for draft decoding.

This release also packages the [kept WAV path](soundtrack-study.md) added after 0.3.0. Install the wheel for the source adapter, then rebuild llama.cpp in a separate checkout. Neither model weights nor precompiled inference binaries are bundled.

# WeightStream 0.3.0

[Video setup and measurements](video.md) · [Инструкция на русском](video.ru.md)

- Added `weightstream-video` for single-job WanGP MiniMax H3 Ref2VA INT8 ConvRot inference. Records 50 AdaLN outputs per step and verifies all 1,000 inputs on replay. The 20-step Euler schedule is unchanged.
- Added optional local reuse of Qwen3-VL conditioning. It is off by default. Keep the embeddings private.
- Included an FFmpeg comparison tool, CPU round-trip fixtures and anonymized telemetry for 16 trials. Full results include the first run, changed inputs, a shared memory pool trial and repeat renders with matching RGB24 and PCM16.
- On the 704 × 896 pair, time with initial recording fell from 1,302.66 s to 747.27 s on replay. At 480 × 608, the installed adapter took 711.62 s with a conditioning miss and 637.75 s with a hit. Individual measurements depend on device and system load.

The installed wheel passed 109 local Windows tests. Both CPU codec round trips were exact. The CPU AdamW integration reproduced 14 updates across four restarts. The source data cover 288 sampled intervals in 16 runs. The high-resolution capture and replay matched on both decoded streams. A separate 896 × 1120 run took 21m06s with a new prompt.

The video adapter is separate from the Klein training and image inference paths. Existing paused jobs require their original environment. The wheel contains the library and command line tools. The source archive includes tests, measurement tables and replay scripts. No private models, embeddings, prompts or media are bundled.

---

# WeightStream 0.2.0

[Run inference](inference.md#run-one-checkpoint) · [Study and traces](inference.md) · [Additional workloads](workloads.md) · [Russian summary](inference.ru.md)

## Inference and disk I/O

- Fixed a collision between aligned read requests at adjacent block boundaries. Both raw and packed paths now retain each buffer with its own futures. The Windows test checks the actual bytes, total requested bytes and queue resets.
- Added `weightstream pack-inference` to build a complete 32-block lossless BF16 cache with a free-space check, CRC verification and publication into a fresh directory.
- Added forward-only cyclic prefetch, placement based on free host and device memory, explicit limits and a single-checkpoint option in the source harness. The source checkout can use a separate inference cache or reuse an existing training cache.
- Included an anonymized 2,000-update training trace, a four-checkpoint comparison and the inference studies since the v0.1.0 tag. The new data include the slower first integration, interrupted high-resolution trial and the differences between a single render and batch throughput.

On one 8 GiB RTX 4060, the corrected queue eliminated 400 resets over 50 steps and reduced denoising time by 10.3% at fixed placement. Across all changes, observed wall time fell from 1,193.113 to 664.583 seconds. All four PNGs matched a shared reference byte for byte. Each configuration ran once with cached text embeddings. Preparing the optional 11.47 GiB cache took 200.508 seconds separately. This was an inference measurement. The training speed figures below come from earlier independent runs.

## Local release checks

The installed 0.2.0 wheel passed all 94 tests on the Windows development machine, including the native file reader, both codecs, the scaled single-adapter CPU fixture, trace replay and pause-state tests. Both codec self-tests passed exact round trips. The published GPU harness then reproduced the private reference PNG using saved embeddings in a separate 50-step check. The new CSV files contain 650 step records across the four configurations, seven other workloads, strength sweep and public runner check. The [study](inference.md) distinguishes wall time from step totals. No private model files, prompt caches or photos are distributed.

## Upgrade

The package version is part of the training recipe signature. Finish or resume existing paused jobs with their original environment. Use a fresh calibration folder for new training jobs. The wheel installs the library and CLI. The source zip also contains the GPU harness, data, tests and figures. Supply your own model, adapter, CUDA environment and pinned Musubi revision. The private ComfyUI wrapper was used for integration testing and is outside this distribution.

---

# WeightStream 0.1.0

First public release for FLUX.2 [klein] Base 9B LoRA training on Windows. WeightStream extends Musubi Tuner with lossless streaming, hardware-aware calibration and a cooperative pause that frees the GPU.

## What ships

- **BF16 streaming** with two lossless CPU codecs, disk prefetch and a byte check of 112 streamed matrices on CUDA.
- **Adaptive disk caching** and **native CUDA allocator rounding** enabled by default. Each training process receives its own allocator configuration. Set `allocator = "default"` for a PyTorch control run.
- **Hardware calibration** using isolated workers, live resource checks, per-resolution memory peaks and timings weighted by dataset frequency.
- **Pause and resume** after completed updates. A verified snapshot covers the trainable model, optimizer, scheduler, sampler cursor and random state. A separate LoRA export is available for inference during the break.
- **Reproducible benchmarks** with anonymized data, analysis scripts and methodology in English. A Russian overview is included.

## Results and limits

On a Windows system with an RTX 4060 8 GiB and 16 GiB RAM, the combined settings measured **24.36 s/step** versus **34.80 s/step** with the original settings. The combined run timed six steps. These pre-release measurements informed the defaults. Long runs and other machines can differ. See the [complete CUDA study](https://github.com/Woonze/WeightStream/blob/v0.1.0/docs/gpu-study.md).

Local validation covered 57 unit tests, CPU AdamW and CUDA AdamW8bit round trips across four restarts, and a four-step Klein training comparison. The pause released GPU memory. The saved optimizer buffers were restored exactly. Independent full-model runs diverged slightly in running loss before the pause and produced different final weights. The tests do not establish image-quality equivalence. See the [restart protocol and measurements](https://github.com/Woonze/WeightStream/blob/v0.1.0/docs/pause.md).

## Installation

Use Python 3.11+, Windows x64, one BF16-capable NVIDIA GPU, a local SSD, a C compiler and the documented Musubi Tuner revision. Follow the [setup guide](https://github.com/Woonze/WeightStream/blob/v0.1.0/docs/setup.md). Previous internal builds used separate development numbering. Start with a new calibration directory for 0.1.0.

```powershell
python -m pip install .\weightstream_klein-0.1.0-py3-none-any.whl
weightstream demo
weightstream doctor
weightstream selftest
```

The release includes source code, a Python wheel and SHA-256 checksums. Users supply the base weights, cached training data and CUDA environment.
