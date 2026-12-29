<p align="center">
  <img src="docs/weightstream.svg" alt="WeightStream — lossless BF16 weight streaming for LoRA training" width="100%">
</p>

<p align="center">
  <strong>Windows x64 · NVIDIA CUDA · FLUX.2 [klein] · MiniMax H3 · llama.cpp · v0.6.0</strong><br>
  <a href="README.ru.md">По-русски</a> ·
  <a href="docs/setup.md">Installation</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/research.md">Experiments &amp; data</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

# WeightStream

**[Qwen3-TTS voice conditioning](docs/voice.md)** · Two sample-identical replay pairs, ten matched speech tests and one cross-process run. Includes a private safetensors cache and a CPU audit.

**[One GPU across text, image and video](docs/dispatch.md)** · Queue admission, history-based estimates, eleven local jobs and a CPU audit of the recorded resource samples.

**[Qwen-Image 2.1 measurements on an 8 GiB RTX 4060](docs/qwen-image.md)** · Two matched 40-step comparisons ran 3.63× and 2.57× faster than default WanGP profile 4. The study also covers native preload, failed equality checks and the conditions for reproducing the tests.

**[0.6.0 · Qwen4 on 8 GiB of VRAM](docs/qwen4.md)** · Two scripts in **5m15s**, down from 12m41s on tuned llama.cpp. The new Windows queue reached **10.34 tokens/s**, 2.91× stock and 1.03× the existing WeightStream cache. The single-read profile won the first comparison. Results cover one RTX 4060 and two repeats per WeightStream profile.

[Build with --multi](docs/qwen4.md#build-and-run) · [11 launches and 23 requests](benchmarks/qwen4_runs.json) · [Audit the results](benchmarks/analyze_qwen4.py) · [Native regression test](tests/moe_multi.cpp)

**[0.5.0 · Predicting reuse and staging expert reads](docs/forecast.md)** · **7.19 tokens/s** across two repeats of the same pair of long scripts. That is **2.42×** the tuned stock llama.cpp baseline and **1.30×** the previous WeightStream profile on this single RTX 4060. No visible output changed at temperature zero. The measured improvement combines the host policy, memory reclamation and read-ahead.

[Build with --forecast](docs/forecast.md#run-this-profile) · [15 new launches](benchmarks/forecast_runs.json) · [Breakdown](docs/forecast.md#what-contributed) · [Benchmark a local prompt](benchmarks/run_moe.py)

**[0.4.0 · Qwen expert caching](docs/moe.md)** · **2.97 → 5.52 tokens/s** across two long writing jobs on an RTX 4060 8 GiB with 16 GiB RAM and a SATA SSD. The two configurations used the same Q4_K_M weights. Visible output matched byte for byte at temperature zero. The new source adapter for llama.cpp b13735 keeps evicted expert slices in RAM.

[Build the server](docs/moe.md#install-on-a-separate-checkout) · [25 launches](benchmarks/moe_runs.json) · [Recalculate the result](benchmarks/analyze_moe.py) · [Limits and controls](docs/moe.md#evidence-and-controls)

**[New in 0.3.0 · WanGP video](docs/video.md)** · On one RTX 4060, a 124-frame MiniMax H3 Ref2VA task at 704 × 896 took **21m43s to render and record the cache, then 12m27s to replay**. The decoded RGB and PCM streams matched exactly. A second cache can reuse conditioning for repeated prompts and reference photos. These numbers compare two runs on one PC, including cache creation on the first run.

[Run a video pair](docs/video.md#run-locally) · [16 measured jobs](benchmarks/video_runs.csv) · [Compare your files](benchmarks/verify_video.py) · [Release notes](docs/release.md)

**[Dialogue study · source tree](docs/dialogue.md)** · On a 294-frame H3 job with a supplied WAV, ordinary replay took **33m23s** and packed replay took **32m31s**. Decoded RGB24 and PCM16 matched between replays. Both replays differed visually from the cache recording at the byte level. [Run locally](docs/video.md) · [Compare three models](docs/dialogue.md#new-takes) · [Recalculate the numbers](benchmarks/analyze_dialogue.py)

**[0.2.0 · BF16 inference](docs/inference.md)** · A single 50-step render went from **19m53s to 11m05s** in four sequential configurations on one 8 GiB RTX 4060. All four PNGs matched the reference byte for byte. The full cache took 3m21s to build once and used 11.47 GiB of SSD space. These runs reused prompt embeddings. Training results are reported separately below.

[![50-step inference results](docs/inference.svg)](docs/inference.md)

[Run with your own LoRA](docs/inference.md#run-one-checkpoint) · [Other workloads and limitations](docs/workloads.md) · [Release notes](docs/release.md)

**Upgrading** · Keep the original environment for a paused training job. Calibration signatures include the version. Use a fresh directory for new training calibrations.

**[2,000-step run and four-checkpoint comparison](docs/panel.md)** · The full training run averaged **23.50 s/step** across 1,999 timed intervals on an 8 GiB RTX 4060. Explore the complete trace, paired generation protocol and CPU tests with `python benchmarks/analyze_run.py`.

WeightStream trains rank-32 LoRAs for FLUX.2 [klein] Base 9B on Windows with one NVIDIA GPU. It extends [Musubi Tuner](https://github.com/kohya-ss/musubi-tuner) with a file-backed weight loader, lossless BF16 compression and hardware-aware calibration. Frequently reused blocks stay compressed in RAM. The loader reads the remaining blocks ahead of time from a local SSD.

**24.36 seconds per step on an 8 GiB RTX 4060.** In [short CUDA trials](docs/gpu-study.md) the adaptive disk cache and PyTorch allocator rounding together reduced weighted step time from 34.80 to 24.36 seconds. Both are enabled by default in v0.1.0. The allocator accounted for most of the change. The combined run measured two steps per resolution. Performance depends on hardware, data and available memory.

| Configuration | Weighted seconds per step | Peak reserved VRAM on 1024 × 1024 |
| --- | ---: | ---: |
| Original cache | 34.80 | 8,062 MiB |
| Adaptive cache | 33.75 | 8,062 MiB |
| Original cache with allocation rounding | 25.18 | 6,692 MiB |
| **Adaptive cache with allocation rounding** | **24.36** | **6,692 MiB** |

- **Calibrate** on real batches at each resolution. The planner estimates disk and RAM needs, then times feasible profiles in isolated workers.
- **Pause and resume** after a completed optimizer update. Export a test LoRA, release the worker's GPU memory and resume at the next step. See [the full protocol](docs/pause.md).
- **Check the numbers** using the [anonymized measurements](benchmarks/cuda.csv) and `python benchmarks/analyze_cuda.py`. The [resolution study](docs/shape-study.md) and [disk study](docs/cache-study.md) describe the earlier prototypes.

Each streamed run checks 112 matrices against the original BF16 file. Independent full-model runs produced different learned weights. The [restart tests](docs/pause.md#local-checks-on-an-rtx-4060) explain what was verified. Image-quality equivalence remains untested.

## Try it in a minute

Python 3.11+ is enough for the offline replay and hardware survey. Run from a checkout.

```console
python -m pip install .
weightstream demo
weightstream doctor
```

`demo` replays three recorded experiments without touching your GPU. `doctor` reads system counters and queries `nvidia-smi`. No model downloads or training take place.

```text
  pack1check          5 steps  mean  31.956s  median  31.285s  17.75 h / 2000 steps
  hybridcheck         4 steps  mean  27.062s  median  26.941s  15.03 h / 2000 steps
* densecheck          6 steps  mean  25.078s  median  25.070s  13.93 h / 2000 steps
```

The replay illustrates selection, using runs of different lengths. Real calibration measures the same number of steps for every candidate.

## Calibrate for your machine

[Set up the Musubi environment, BF16 checkpoint and cached dataset](docs/setup.md) first. Use an idle GPU. These examples assume a Windows PowerShell session at the repository root.

```powershell
weightstream selftest
weightstream plan --gpu 0 --directory D:/
Copy-Item examples/recipe.toml local.toml
Copy-Item examples/dataset.toml local.dataset.toml
```

Edit both local files and prepare the dataset caches. Then run the two commands separately.

```powershell
weightstream optimize --config local.toml --trial-steps 4
```

**This runs real short training jobs.** The planner sizes the host cache, screens GPU memory and disk space, then tests feasible profiles one at a time. Each process starts from the same base weights and seed. One warm-up is excluded. The example recipe covers all resolutions and weights the means by the training mix. Allow at least one measured step per resolution. Review `report.json` and `selection.json` before starting.

```powershell
weightstream train --config local.toml
```

Training starts from step zero. The selected profile changes data movement and activation placement. The rank, precision, dataset, seed, optimizer and learning rate stay fixed across candidates. [See the selection rules](docs/architecture.md).

## Scope

| Component | Support in v0.2.0 |
| --- | --- |
| Offline replay | Standard library, Python 3.11+ |
| Native codec tests | Little-endian x86-64, local C compiler |
| Inference | Forward prefetch, automatic placement and optional full cache. The source checkout includes a single-checkpoint and panel harness. |
| Training | Windows x64, one NVIDIA GPU with native BF16, local SSD |
| Model | Native single-file BF16 FLUX.2 [klein] Base 9B, 8 double and 24 single blocks |
| Integration | Musubi Tuner 0.3.6 source snapshot, private offloader hooks |
| Outside current scope | Quantized or sharded DiTs, other models, multi-GPU, automatic crash recovery, video training |

The package includes the integration and C sources. Bring your own training environment, weights and data. All generated caches and run artifacts stay local. Keep run folders private.

## Explore the project

- [Research notebook](docs/research.md) covers the original slowdown, the ablations, process reads and the next validation protocol.
- [Architecture](docs/architecture.md) follows one block from disk to a CUDA tensor.
- [Setup and troubleshooting](docs/setup.md) covers compiler selection, caching, commands and output files.
- [Release notes](docs/release.md) cover defaults, compatibility, tests and limitations.

## License and credits

WeightStream code is available under the [MIT License](LICENSE). Musubi Tuner, third-party libraries, model weights and datasets retain their respective terms. Thanks to the Musubi Tuner maintainers for the underlying trainer and its host-to-device streaming implementation. [Related projects and primary references](docs/research.md#related-work).
