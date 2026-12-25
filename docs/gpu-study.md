# Klein Base 9B on an 8 GiB RTX 4060

[Setup](setup.md) · [Raw step measurements](../benchmarks/cuda.csv) · [Pause validation](pause.md#local-checks-on-an-rtx-4060)

**Fastest observed configuration** · The balanced profile with the adaptive disk cache and native allocator rounding averaged **24.36 s/step**. Six timed steps ranged from 24.266 to 24.578 s across all three resolutions. The weighted mean was 30.01% below the matched legacy baseline and 22.12% below the earlier long-run mean. The latter comparison uses a different sampling order. Treat these numbers as short-run evidence.

## A paired test of two streaming changes

Does reading less from disk improve step time? Does moving eight additional blocks' activations to the CPU help at 4,096 image tokens? The short trials favor adaptive caching on this machine. Extra activation offload reduced live tensor storage at 1024 × 1024, while the peak memory held by the PyTorch allocator stayed high.

| Configuration | First pass, s/step | Reverse pass, s/step | Mean, s/step | Requested MiB/step | 1024², s/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original disk cache, balanced | 37.00 | 32.60 | 34.80 | 6,395 | 55.39 |
| Adaptive disk cache, balanced | 36.17 | 31.33 | 33.75 | 5,991 | 54.73 |
| Adaptive disk cache, shape-guard | 37.53 | 39.41 | 38.47 | 5,991 | 63.34 |

Adaptive placement and the dense codec reduced requested payload by **6.32%**. The weighted mean step time fell by **3.03%**. Both pairs favored the new cache. The observed difference was smaller than the variation between passes. The two activation comparisons favored balanced. The guard added about 14% to the mean time on this setup. These pilot results do not predict a universal speedup.

At 1024 × 1024 the guard reduced peak live allocations from 5,973 to 5,747 MiB. Peak reserved VRAM stayed at 8,062 MiB in both passes. Allocation peaks and reserved memory describe different quantities. This measurement alone cannot establish the cause of the slowdown.

## Method and limitations

- Windows, RTX 4060 8 GiB, 16 GiB system memory, local SSD. Internal pre-release wheel 0.4.0a1, before the first public version 0.1.0, Musubi f8a1b03, Python 3.11, PyTorch 2.10.0+cu130, Accelerate 1.15.0 and bitsandbytes 0.51.0.
- Full BF16 Klein Base 9B, rank and alpha 32, AdamW8bit, learning rate 0.0001, batch size 1, fixed seed 42. The GPU ring held two blocks per family. Host memory cached three double and nineteen single blocks with four I/O workers. Each worker verified 112 streamed matrices on CUDA against source bytes.
- Six fresh GPU processes in the order `legacy1 → dense1 → guard1 → guard2 → dense2 → legacy2`. Every worker used the same coverage schedule. An unmeasured 912 × 1136 warm-up preceded one timed visit each to 1024 × 1024, 832 × 1248 and 912 × 1136. Multiply the three times by 12, 14 and 54 respectively and divide their sum by 80. The table averages two such weighted results per configuration.
- The lab used the packaged worker directly with fixed profile fields and disposable probes. An existing verified 4,059 MiB legacy payload was reused by hard link. Free space limited the adaptive budget to 3,455 MiB. The adaptive file used 3,228 MiB across six spans and took 86.8 s to build. Payload counts include repeated reads and prefetch. File sizes, free space and cache contents differed across the disk comparison. The activation comparison shared the same physical file.
- Process initialization, the first update, cache creation and checkpoint I/O are excluded. Only two samples per resolution per configuration are available. The comparison covers these inputs and this machine. It does not test final image quality. A separate 219-interval production trace averaged 31.27 seconds including ordinary saves. Its sampling order and workload differ from the coverage schedule.

For a new machine with adequate disk space use the [cache protocol](cache-study.md#measure-the-real-effect-on-an-idle-gpu) and [activation protocol](shape-study.md#a-controlled-test). Use multiple passes on a free GPU before adopting a profile. No global memory, power or driver settings were changed.

## Reusing similar allocation sizes

The activation test changed peak live allocations without lowering the memory reserve. A follow-up test used [PyTorch's native allocator rounding option](https://docs.pytorch.org/docs/2.10/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf) so requests of similar sizes could reuse cached blocks. This changes allocation sizes. The model weights, training precision, batch size and input resolutions stayed fixed.

With the legacy disk cache, two independent runs (`round1` and `round2`) took **25.20 and 25.16 s/step**. Their average was 27.65% below the original weighted average of 34.80 s/step. The square inputs took 25.67 and 25.34 seconds. Peak reserved VRAM on the square dropped from 8,062 to 6,692 MiB, even though peak live allocations rose from 5,973 to 6,089 MiB. This pattern is consistent with improved allocator reuse. These later runs were consecutive and unblinded. Longer training, other GPUs and other resolution mixes need independent validation.

To try this on an idle NVIDIA machine, use a fresh work directory in a separate PowerShell session with the supported Musubi environment. In the public 0.1.0 release, the default recipe sets `allocator = "round16"`. This applies `backend:native,roundup_power2_divisions:16` in every worker before PyTorch starts. The recipe fingerprint includes this choice.

```powershell
weightstream optimize --config local.toml --trial-steps 6 --timeout 1200
```

For a control, set `allocator = "default"` in a copy of the recipe and rerun the same command with a fresh work directory. Record the selected profile, the actual cache budget, GPU memory peaks and timings per resolution. For the archived fixed-profile trials, `python benchmarks/analyze_cuda.py` recomputes the scores without CUDA.

## Combined follow-up

The final `combined` process rebuilt the adaptive file with the same six spans and byte count. The first update was a warm-up. Two cycles followed with native allocator rounding enabled. Both cycles used a common GPU process. All 112 streamed matrices passed the byte check.

| Resolution | First visit, s | Second visit, s | Peak reserved MiB |
| --- | ---: | ---: | ---: |
| 1024 × 1024 | 24.578 | 24.266 | 6,692 |
| 832 × 1248 | 24.437 | 24.390 | 6,692 |
| 912 × 1136 | 24.344 | 24.313 | 6,692 |

Use the [pause results](pause.md#local-checks-on-an-rtx-4060) separately. The four-step restart experiment used the original allocator and disk cache. Long-run stability, restart equivalence specifically under the combined settings and image quality remain open checks.
