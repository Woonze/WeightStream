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
