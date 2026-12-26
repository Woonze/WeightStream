# Run WeightStream

For generation, see [single-checkpoint inference](inference.md#run-one-checkpoint). Training signatures include the package version. Resume paused work with the original package, environment and recipe. Start a fresh calibration in a new folder for 0.2.0.

[Overview](../README.md) · [Calibration rules](architecture.md) · [Benchmark protocol](research.md)

## 1. Prepare an environment

For a replay, install the checkout with `python -m pip install .` in a Python 3.11+ environment. The build backend needs setuptools 77 or newer. For training, use a separate Windows x64 environment with a CUDA build of PyTorch and a working Musubi Tuner installation.

The prototype used the [Musubi Tuner source snapshot at f8a1b03](https://github.com/kohya-ss/musubi-tuner/tree/f8a1b03794a49239a3539015075f5123d6c07d66), version 0.3.6. Match that revision before debugging the internal API. The package does not choose a torch wheel or change your CUDA environment.

If setting up from scratch, clone Musubi into a separate directory and follow its [installation instructions](https://github.com/kohya-ss/musubi-tuner#installation) for the corresponding CUDA build. Pin the source before installation.

```powershell
git clone https://github.com/kohya-ss/musubi-tuner.git ../musubi-tuner
git -C ../musubi-tuner checkout --detach f8a1b03794a49239a3539015075f5123d6c07d66
```

From the WeightStream checkout, with that environment activated, verify the upstream entry point and install this package.

```powershell
python -m musubi_tuner.flux_2_train_network --help
python -m pip install .
python -m weightstream --version
weightstream doctor --gpu 0 --directory D:/
weightstream selftest
weightstream plan --gpu 0 --directory D:/ --json
```

`selftest` builds the bundled C sources with a local compiler. Use a Visual Studio x64 developer shell with MSVC, or put a working x64 Clang, GCC or TinyCC toolchain on PATH. Set `WEIGHTSTREAM_CC` to a trusted compiler executable if needed. `WEIGHTSTREAM_HOME` overrides the default `~/.cache/weightstream` native library directory. Choose a private, writable location. No precompiled DLLs are shipped.

`plan` uses the default recipe's disk reserve. It returns code 2 if the screen blocks training. `doctor` still returns the snapshot on a busy machine. Use the physical GPU index from `nvidia-smi`. Do not start calibration alongside another GPU workload.

## 2. Bring your files

Follow [Musubi's FLUX.2 guide](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/flux_2.md) and obtain the native BF16 `flux2-klein-base-9b.safetensors`, the FLUX.2 `ae.safetensors` autoencoder and the matching Qwen3 8B text encoder. For a sharded text encoder, keep all parts together and pass the first file. The **DiT** itself must be a single native BF16 file. The adapter depends on tensor order and alignment. A converted file may fail validation.

```powershell
Copy-Item examples/recipe.toml local.toml
Copy-Item examples/dataset.toml local.dataset.toml
```

Edit the two files. Recipe paths resolve relative to the recipe. Use absolute paths with forward slashes inside the Musubi dataset file. Set `work_dir` to a **new** directory on an SSD. Use `disk_cache = false` to disable the optional disk copy. Use your own image and matching caption files.

## 3. Prepare the Musubi caches once

Skip this section if you already have matching latents and text features. Replace the example paths. These are upstream preprocessing commands with their own memory requirements.

```powershell
python -m musubi_tuner.flux_2_cache_latents --model_version klein-base-9b --dataset_config local.dataset.toml --vae D:/models/ae.safetensors
python -m musubi_tuner.flux_2_cache_text_encoder_outputs --model_version klein-base-9b --dataset_config local.dataset.toml --text_encoder D:/models/qwen3/model-00001-of-00004.safetensors --batch_size 1
```

The BF16 text encoder alone can exceed 8 GiB. If it does, prepare the text cache on a machine with enough memory or use the upstream `--device cpu` option with sufficient host RAM. The original 8 GiB prototype prepared its text features separately with CPU offload. WeightStream currently optimizes DiT training only. Confirm that preprocessing finished successfully before benchmarking.

## 4. Measure, inspect, train

The default `allocator = "round16"` sets `PYTORCH_ALLOC_CONF=backend:native,roundup_power2_divisions:16` inside each worker before importing PyTorch. This helps the CUDA allocator reuse blocks between similar image sizes. To use PyTorch defaults, select `allocator = "default"`. Both policies clear inherited `PYTORCH_ALLOC_CONF` and `PYTORCH_CUDA_ALLOC_CONF` values in the child process. The parent shell and other applications keep their original settings. The policy is stored in `report.json`, `selection.json` and the run fingerprint. Changing it requires recalibration. [See the measured results](gpu-study.md).

The example uses `probe_sampling = "coverage"` for one ordinary image dataset with batch size 1. Set the number of measured steps to at least the number of distinct resolutions. Budget twice that number for two visits per resolution. For multiple datasets or a different sampler, use `"natural"`, the default for recipes without this field. Coverage changes only disposable probes. See the [paired activation test](shape-study.md#a-controlled-test) for a comparison that holds disk placement fixed.

The default `cache_policy = "adaptive"` favors frequently read blocks and uses the dense codec. Select `"reordered"` to test the same placement with the original codec or `"legacy"` for the original ten targets. Use a new work directory when upgrading from a private development build. See the [paired GPU comparison](cache-study.md#measure-the-real-effect-on-an-idle-gpu) for a controlled test.

```powershell
weightstream optimize --config local.toml --trial-steps 4 --timeout 1200
Get-Content runs/experiment-01/report.json
Get-Content runs/experiment-01/selection.json
```

The timeout is in seconds per trial, including model loading and the first-forward audit. Building a shared disk cache comes before the timed trials. Increase the timeout if a slow drive causes a false timeout. Use at least two measured steps and leave room for warm-up and a final guard step. The example uses four to keep pilot cost manageable. For a more reliable comparison, use 12 or more when time permits.

Ordinary saves export LoRA adapters for inference. Use [Pause & Resume](pause.md) to also preserve training state and exit the GPU worker. To schedule a break, append `--pause-at 200` to the command below. After `paused`, use `weightstream resume --config local.toml`. Upgrading requires a new work directory and calibration.

Once satisfied, run

```powershell
weightstream train --config local.toml
```

The original recipe, selected GPU and calibration folder must remain available. Full training writes progress to the terminal and `training/steps.csv`. Musubi saves the adapters under `training/`. An interrupted or completed run is never overwritten. Choose another work directory and recalibrate for a new run.

| Local file | Contents |
| --- | --- |
| `report.json` | Hardware, candidates, statuses, timings and elapsed probe time |
| `selection.json` | Winner, device UUID, cache choice and input fingerprint |
| `blocks.bin` and `blocks.json` | Optional packed model data and private index |
| `<profile>/probe.log` | Per-trial console output |
| `<profile>/steps.csv` | Step number, wall time after warm-up, running loss, torch reserved MiB and stream counters |
| `<profile>/result.json` | Completed trial, streamed matrix count and peak torch allocation |
| `<profile>/job.json` | Internal launch parameters, including local paths |

## If something fails

- **Blocked by hardware screen** — check free VRAM, GPU utilization, available RAM and the output drive. Free resources manually and rerun `plan`.
- **No complete trial** — inspect each `probe.log`. Check the upstream revision, cached dataset, optimizer availability and available memory. The tool leaves no winner when every trial fails.
- **Alignment, direct read or cache errors** — use a local SSD, a supported original checkpoint and a fresh work directory. Check for network paths, compressed files or an incomplete transfer.
- **Weight mismatch** — stop using the affected cache. Verify the source file against its distributor and report the failing tensor name with a redacted configuration.
- **GPU changed or recipe changed** — use a new directory and recalibrate. Avoid editing a selection manually.

Run folders can contain personal paths, hardware identifiers and model bytes. Only share reviewed aggregate timings.
