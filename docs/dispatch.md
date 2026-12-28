# Sharing one GPU across text, image and video jobs

[Русский](dispatch.ru.md) · [Policy](../src/weightstream/dispatch.py) · [Eleven jobs](../benchmarks/dispatch_runs.json) · [Timeline](../benchmarks/dispatch_samples.csv)

A local production queue ran eleven jobs on a Windows PC with one RTX 4060 (8,188 MiB reported) and 16,216 MiB of physical RAM. It kept the requested inference settings. There was no overlap between the measured worker intervals. During the 50-step BF16 photo, available physical memory fell to 233 MiB even with 28,761 MiB of commit headroom. The page file helps keep allocations possible. It cannot provide RAM bandwidth. This is a practical reason to start one heavy job at a time on this host.

## Use the policy

The caller measures **available** capacity in MiB, checks its external queues, and supplies the ready jobs in submission order. Only the host application holds the single-worker lock and runs processes.

```python
from weightstream.dispatch import Demand, Snapshot, forecast, hold, select

chosen = select([(2, "photo", "A"), (1, "video", "B")], previous="video")
minimum = Demand(vram=5400, ram=2500, commit=16000, work_disk=3200)
need, estimate = forecast("photo/50/896x1120", minimum, [])
free = Snapshot(6100, 3600, 28000, 1200, 10500, 12)
assert chosen == "A" and hold(free, need) == ""
```

* `select` prioritizes higher priority, then matching the previous profile and then queue order. In this application the profile used for selection is the engine family. The application clears affinity after two consecutive jobs in that family. Each measurement includes a fresh worker. Affinity alone has no demonstrated loading benefit here.
* `hold` returns a reason when telemetry is missing, another queue is active, GPU utilization is at least 65%, or a minimum for system disk, work disk, commit, RAM or VRAM is missed. These are local admission thresholds. A later allocation can still fail.
* `forecast` takes the last eight matching successful observations in chronological order. The estimate is their median duration. With two or more observations the second highest measured additional demand can raise the VRAM, commit and work disk floors. A single high outlier cannot raise them. A caller should include mode, dimensions, schedule and other significant settings in the history key. History was added after the qualification queue was started. Its behavior is unit tested. The timing table measures first-run dispatch.

## Observations

| Job | Worker seconds | Earlier control, s | Sampled GPU use, MiB | Verification |
|---|---:|---:|---:|---|
| FLUX.3 Klein | 195.247 | 204.125 | 2801 | RGB match |
| Qwen4 35B | 161.333 | — | 7890 | 1 133 tokens |
| FLUX.2 Klein BF16 | 1023.808 | — | 7610 | graph, 50 steps |
| MiniMax H3 | 1947.948 | 1972.281 | 7836 | 294 RGB24 + PCM16 |
| MOV 0 ms | 1.771 | — | 1213 | bitstream + PCM24 |
| MOV +80 ms | 1.200 | — | 1213 | bitstream + PCM24 |
| LongCat Avatar | 2599.906 | 2672.610 | 7880 | 309 RGB24 + PCM16 |
| Qwen-Image q0 resident | 289.902 | — | 5749 | 40/40 + RGB q1 |
| Krea 2 Turbo | 239.502 | 243.750 | 3027 | RGB match |
| Qwen-Image q1 stock | 1209.033 | — | 2858 | 40/40 + RGB q0 |
| Qwen-Image q2 resident | 276.247 | — | 5916 | 40/40 + RGB q1 |

## Qwen-Image speed and repeatability

Three jobs shared the same configuration and task files. They ran in order, first resident (q0), then stock profile 4 with the observer (q1), then resident again (q2). q0/q1 measured **4.17×**. The q1/q2 repeat measured **4.38×**. All three matched on step hashes, output tensor and RGB. The measurements include loading and other activity, including a browser check during q0. Both ratios use the same control and cover a single image on one machine.

For Qwen the JSON fields baseline_s, first_difference and rgb_match refer to historical b0. **Both** q0 and q1 differ from b0 at step 1 with a mean absolute channel difference of 3.75677 out of 255. Both match archived b2 and b3, which used native preload and resident loading. We exclude speed comparisons against b0. The cross-session divergence remains unexplained. See q_pairs for all recorded comparisons.

## Reading the numbers

The worker clock includes startup and teardown but excludes queue wait. The two exports used previously rendered sources with matching dialogue. The script and BF16 photo form a linked pair. The other media jobs used fixed inputs from prior runs. This mix exercises real engine switches. Each earlier time is a historical observation on the same PC. System load, disk cache and model residency can change. One pair cannot establish a scheduler speedup.

* The text job completed 1,133 tokens at 10.0393 tokens/s during decoding. The server reported 1,133 predictions and a rate based on 1,132 intervals in 112.757 s. Prefill took 26.754 s. The returned scene description was used verbatim in the BF16 photo graph. The submitted graph matched ComfyUI history and all 50 steps were observed. Median time for steps 2–50 was 15.229 s. There is no paired pixel control for this new prompt.
* All four stills used 896 × 1120. FLUX.3 and Krea ran their existing native profiles. For Qwen-Image the earlier control was WanGP profile 4 and the new run used [resident loading](qwen-image.md). The collector compared raw RGB hashes and the 40-step trajectory. Match applies to this pair and weight format only.
* [H3](video.md) replay had a conditioning hit, staged 20 tables and verified all 20 steps. Both H3 timings used replay. Recording a new prompt incurs a separate cost. LongCat ran natively. Its four cumulative clips had 93, 173, 253 and 309 frames. A request for 704 × 896 produced 704 × 880 at 25 fps, as in the original run. H3 produced 704 × 896 at 24 fps. Each final video matched its own earlier control in decoded RGB24, PCM16 and stream metadata.
* The two edits copied the compressed video and checked every sample of the MOV PCM24 against the selected stereo WAV interval. The distribution MP4 uses AAC. Moving pixels during an optional mouth-motion study and speech synthesis through an external tool fall outside these checks.
* The 1117 periodic samples are machine-wide observations taken about every seven seconds. Short remuxes each have just one sample. Peaks can be missed. Windows available commit includes paging capacity. Totals include desktop and browser activity. The 11 unsuccessful setup and editor checks are counted separately from the eleven completions. Issues included missing runtime files and a compressed HTML response required by a local interface. The setup was corrected and affected paths rerun.

## Recheck without a GPU

```sh
python benchmarks/analyze_dispatch.py
python -m unittest discover -s tests -p "test_dispatch*.py" -v
```

The repository contains numeric summaries and relative-time samples. Local verification read the private task records, images, decoded audio and video. Public tests can check ranges, counts, timing, observed minima, graph and comparison flags and transcription of measurements. Repeating the actual generations or independently recomputing media equality requires the original private assets and engines.
