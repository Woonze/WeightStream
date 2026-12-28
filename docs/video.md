# MiniMax H3 video in WanGP

[Русский](video.ru.md) · [Raw trials](../benchmarks/video_runs.csv) · [Sampled intervals](../benchmarks/video_steps.csv) · [Adapter](../src/weightstream/video.py)

WeightStream 0.3.0 can reuse modulation tensors in a second local WanGP process. The first job renders a video and records the tables. Each subsequent job can change the prompt, photos and seed, provided its actual time embeddings match. An optional second cache can also avoid repeating Qwen3-VL encoding when the prompt and reference presentation are identical.

## Kept soundtrack (source tree)

[First 294-frame trial](soundtrack-study.md) · [Two GPU replays and three new takes](dialogue.md)

For a speaking shot, start with the reference image configuration below. Supply
one local WAV through the following fields in the flat task JSON.

```json
{
  "audio_prompt_type": "AS",
  "audio_guide": "D:/jobs/speech.wav"
}
```

In WanGP 22.02 this sends the waveform to H3 as a timing condition. The adapter
checks the mode and file path. WanGP reads the audio. Disable additional guides,
voice replacement and audio postprocessing. Keep the speaker's mouth visible and
explicitly request synchronized speaking in the shot description. Avoid writing
out the dialogue or assigning a reference label to the soundtrack. Inspect lip
closures and pauses afterwards. The video encoder can change the audio sample
rate and codec. Keep the source WAV for editing.

Use the record and replay commands below with a **fresh cache directory for AS**.
The adapter separates the schedule signatures before loading tables. Existing
non-AS signatures retain their original format. The waveform stays outside
the schedule key because the cache supplies time-dependent modulation only.
Every block still checks its live time input. A different duration or packing
can require a new recording even in the same mode. Only use trusted local
assets. This feature is in the source tree, outside the 0.3.0 wheel.

To check a completed cache locally, use the WanGP Python environment with
the current package installed and run this command from the repository root.

```powershell
python benchmarks/audit_video_tables.py D:\jobs\h3-soundtrack
python benchmarks/audit_video_tables.py D:\jobs\h3-soundtrack --stage-tables
```

The audit exercises the real replay code on CPU using captured time inputs.
It concatenates each projection's six outputs, checks their raw bytes against
the stored tensor and counts rows identical to the same position in step one.
The count measures redundancy. No rows are removed. A second render and a
decoded stream comparison are still required to establish video equivalence.

### Packed replay

Append `--stage-tables` to **replay** to stack the current step's projections on the host and transfer them together. The same stored files serve both modes. The worker checks free CUDA memory before staging and falls back to one projection at a time if the pack cannot fit with a 128 MiB margin or the allocation raises a CUDA OOM. Other allocations can still fail. Look for `WeightStream staged steps` and the final completion message. A lower count means fewer packed steps. This option is off by default.

The schedule uses a stable computation identifier, `h3-adaln-v1`. Replays also try the exact signatures derived from versions 0.3.0 through 0.6.0 with the current runtime fields. This retains the conditioning key for a compatible older recording. Changed model stamps, tracked source files, device, configuration or time inputs still invalidate reuse. Keep the entire job local and compare the decoded results before adopting it.

## Run locally

Use an existing, trusted WanGP installation that already renders the task by itself. The measured environment was Windows x64, Python 3.11, PyTorch 2.10.0+cu130, WanGP 22.02, MMGP 5.3.0, NVIDIA RTX 4060 8 GiB and 16 GiB system memory. WeightStream uses WanGP's installed PyTorch, safetensors, kernels and checkpoints. The standard library CLI and Klein tools remain usable without those optional dependencies.

Use a separate environment for a paused Klein job. Installing a different version changes the training recipe signature.

1. Export a flat settings JSON for a single MiniMax H3 Ref2VA video. Use the full **MiniMax-H3-Ref2VA_int8_convrot.safetensors** with transformer quantization set to INT8. This adapter does not target pruned, hybrid, distilled, GGUF or other H3 variants.
2. Set one starting frame and at least one separate reference picture. The tested fields are `image_prompt_type="S"`, `video_prompt_type="I"`, `sample_solver="euler"`, 20 steps, fixed nonnegative seed, batch and repeat both 1. Disable LoRAs, skipping, refiners, control, end frames, custom sigmas and prompt enhancement. Use absolute local paths. The working directory during execution is the WanGP app folder.
3. In the **WanGP Python environment** install the release wheel or run `python -m pip install .` from this repository. Use a new cache directory and separate, empty output directories on a drive with sufficient free space. Run one job at a time.

```powershell
$app = 'D:\WanGP\app'
$task = 'D:\jobs\scene.json'
$cache = 'D:\jobs\h3-tables'
python -m weightstream.video record --app $app --task $task --cache $cache --output D:\jobs\first --conditioning
python -m weightstream.video replay --app $app --task $task --cache $cache --output D:\jobs\second --conditioning
```

The equivalent executable is `weightstream-video`. Running a JSON directly in WanGP does not activate WeightStream. This command uses WanGP CLI profile 4 and its existing models. It runs in its own process and leaves the application source intact. Set your normal WanGP cache and temporary directories on a drive with room for its working files. The adapter does not install checkpoints.

**Check the first pair before using a new configuration.** Run the same task twice and compare the files with a single FFmpeg build. From the source archive, replace the MP4 names below with the names WanGP emitted.

```powershell
python benchmarks/verify_video.py D:\jobs\first\clip.mp4 D:\jobs\second\clip.mp4 --bin-dir "$app\ffmpeg_bins"
python benchmarks/analyze_video.py
```

The first command streams decoded RGB24 and PCM16 into SHA-256, checks stream format and byte counts and exits nonzero on any difference. It does not compare the MP4 container, metadata, model states or uncompressed predictions. The second command validates and summarizes the supplied measurement CSV files. Without the private inputs it cannot regenerate the videos.

## How replay works

Every one of 50 transformer blocks applies a large adaptive layer normalization projection to a time embedding. In the measured checkpoint the linear layers contain about 12.1 GiB of INT8 matrix entries in total, before scale and bias storage. Their outputs can be substantially smaller than the weights that produce them.

- **Record.** A forward hook captures the six projection outputs per block in their original dtype, with the time input for each of 20 steps. The table files occupied 581,328,640 bytes in the larger paired trial. One table is loaded at a time. The manifest is committed only after all 1,000 calls and one successful video output.
- **Replay.** The adapter removes just those linear modules from the live model before MMGP plans transfers. It supplies the recorded values in the original six views. No checkpoint is rewritten. Graph capture is disabled for this integration. The remaining layers run for all 20 steps.
- **Checks.** Each step file is hashed before decoding. The adapter checks the input shape, dtype, ordered block visits and byte equality against the recorded input. It accumulates equality on the GPU and checks once per step. A mismatch aborts the job. At most the current step has used unverified entries before rejection. A rejected render must be discarded.
- **Conditioning.** With `--conditioning`, the native key covers prompt text, dtype and presentation, including frame contents and timestamps. The runtime signature scopes the cache. An exact match restores the encoder context and tags. A miss runs the encoder and stores a separate entry. Changing resolution can also change the reference presentation. Omit the flag to avoid persisting these private embeddings.
- **Compatibility.** Runtime checks include file identity, size and timestamps for loaded weights, source hashes, configuration, GPU model and Torch version. Large checkpoints are not fully hashed at every launch. This assumes trusted immutable files and a single writer. These checks do not authenticate a cache supplied by a third party. Rebuild in a new directory after changing weights, kernels, hardware or the application.

Keep the cache private, particularly embeddings derived from images and text. A failed record may leave partial files. Choose a new directory on retry. Internal WanGP interfaces can change between builds. If a configuration is rejected, run the original task in WanGP, then record a fresh table with a supported setup. Do not ignore a mismatch.

## Results on one 8 GiB GPU

| Trial | Size | Path | Wall | Mean step | Process reads per step |
|---|---|---|---:|---:|---:|
| 1 | 480 × 608 | Prototype capture | 1,313.66 s | 56.54 s | 26.52 GiB |
| 2 | 480 × 608 | Prototype replay | 702.69 s | 29.41 s | 14.35 GiB |
| 3 | 480 × 608 | Shared pool trial | 700.89 s | 29.30 s | 13.71 GiB |
| 9 | 704 × 896 | Capture | 1,302.66 s | 58.76 s | 27.78 GiB |
| 10 | 704 × 896 | Replay, conditioning hit | 747.27 s | 33.81 s | 14.46 GiB |
| 11 | 704 × 896 | New inputs | 747.67 s | 31.44 s | 15.39 GiB |
| 12 | 704 × 896 | New inputs | 779.79 s | 32.89 s | 15.74 GiB |
| 14 | 480 × 608 | Installed package, conditioning miss | 711.62 s | 29.88 s | 14.44 GiB |
| 15 | 480 × 608 | Installed package, conditioning hit | 637.75 s | 28.97 s | 14.09 GiB |
| 16 | 896 × 1120 | New inputs, larger frame | 1,265.69 s | 56.72 s | 16.04 GiB |

Trial 16 averaged 99.5% device utilization and peaked at 8,038 MiB. It changed both the composition and the frame size. It demonstrates feasibility at this size, without establishing a resolution-only effect. The 704 × 896 trial 12 was rejected during visual review because distant faces lacked detail. Replaying a calculation exactly can preserve its defects too.

The decoded streams matched across trials 1, 2, 3, 14 and 15. Trials 9 and 10 also matched. The first pair at 704 × 896 measured **1.74×** from capture to replay. New input jobs ran all encoder layers. The two jobs averaged 92% and 98% GPU utilization during the sampled interval, leaving little idle GPU time to recover by adjusting disk I/O alone.

The warm 480 × 608 run saved 64.94 seconds compared with the earlier replay implementation. The miss took 8.93 seconds longer. In a separate memory experiment, a two-block ring and a shared pin pool with a 2,304 MiB floor saved just 1.8 seconds and raised peak device usage by 182 MiB. The release keeps the normal profile. These are single runs with uncontrolled background load. They do not isolate the effect of any single change.

## Measurement protocol

All trials used 124 frames at 24 fps and 20 Euler steps on the same PC. The 704 × 896 jobs have 2.16 times as many pixels as 480 × 608. The final job tests a larger frame. The capture job includes writing tables and describes the cost of the first render. There is no unmodified WanGP time for the same task in this dataset. Memory pressure, other programs and OS file caching varied.

Wall time spans process launch through exit and monitor shutdown. The local analysis and checksum comparison ran afterwards. A separate sampler polled about every two seconds, reading process-tree I/O counters, system memory and device-wide GPU utilization. Denoising intervals use the first sample following each progress line. They omit the first step and any step without a recorded endpoint. I/O includes cached reads. Device-wide utilization includes other processes. The individual intervals have sampling error. Avoid interpreting sub-second changes as reliable speedups.

Trials 1–8 used the original adapter. Trials 9–13 and 16 use the release implementation with a separate conditioning cache. Trials 14–15 repeat the earlier control using the installed package. The first high-resolution worker successfully wrote its video and manifest, then a second completion check in WanGP's supervisor incorrectly failed. We retained its original elapsed time and verified the worker's output. The release runs the one-shot adapter as the worker to avoid duplicate finalization. Subsequent comparisons use the same rendered inputs.

Results are specific to these tasks. A different sequence length, time grid or model can invalidate the tables. No throughput guarantee applies to other hardware or other video architectures.
