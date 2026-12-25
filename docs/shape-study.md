# Why a fast four-step pilot missed the long steps

[Overview](../README.md) · [Timings and inferred sizes](../benchmarks/shape_trace.csv) · [Analysis script](../benchmarks/analyze_shapes.py)

## What the long run showed

The earlier six-step dense pilot averaged 25.08 seconds. On the same Windows RTX 4060 prototype, steps 2–160 averaged **30.92 seconds**. Holding that pace for 2,000 steps would take **17.18 hours** before extra checkpoint and setup time. Two distinct clusters explain much of the difference.

![Two epochs with long steps marked by inferred resolution where available](shapes.svg)

| Window | Timed steps | Mean | Median | Over 40 s |
| --- | ---: | ---: | ---: | ---: |
| Epoch 1 after warm-up | 79 | 30.00 s | 25.79 s | 12 |
| Epoch 2 | 80 | 31.82 s | 26.88 s | 12 |

The short cluster ends at 34.05 seconds and the long cluster starts at 49.51. The cutoff of 40 seconds separates them in this trace. The 24 long steps accounted for **27.47% of elapsed step time**. Among 153 contiguous four-step windows wholly inside one epoch, 85 contained zero long steps. At 12 steps, 19 of 137 windows still missed them. These overlapping windows describe this run and are dependent samples.

## Which batches were slow?

| Inferred second-epoch bucket | Image tokens | With 512 text tokens | Matched steps | Mean | Over 40 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 912 × 1136 | 4,047 | 4,559 | 50 | 26.96 s | 0 |
| 832 × 1248 | 4,056 | 4,568 | 13 | 26.54 s | 0 |
| 1024 × 1024 | 4,096 | 4,608 | 11 | 59.63 s | 11 |

**How the labels were inferred.** The original trainer recorded step completion times without tensor shapes. File sizes separated the three latent shapes in the local cache. The zero-worker loader and Accelerate's one-batch look-ahead mean that a file opened immediately after step N normally belongs to step N+2. We explored offsets 0–3. The two-step alignment separated the two timing clusters. The table keeps unique matches within 250 ms of a recorded boundary, excluding the epoch transition and missing or ambiguous entries. Of 80 second-epoch steps, 74 could be labeled. A later spot check on steps 163–171 with the same offset put the one long step at 1024 square again.

The timing data are direct observations. The labels are retrospective estimates affected by last-access updates and prefetching. The offset was selected on this trace. No raw file paths, access timestamps, filenames or images are included. The new worker records actual latent shapes in the training loop.

## Competing explanations

- **Additional disk traffic.** In the [earlier counter trace](cache-study.md), steps 2–9 averaged 6,392 MiB of process reads. Step 10 took 52.44 seconds with 6,420 MiB. The time spent below 160 MiB/s increased from 10.87 to 38.60 seconds. Volume alone does not explain the extra time. Read latency and queue contention still warrant measurement.
- **A jump in Windows shared memory.** Across 135 process-counter samples at two-second intervals spanning parts of steps 159–167, reported dedicated use stayed at 7,061 MiB and shared use at 1,354 MiB. These readings were unchanged through the 62-second step 161. They do not measure page movement or allocator peaks.
- **Sequence length.** Including text, the longest sequence is about 1.1% longer than the shortest. Even a quadratic attention term grows by only about 2.2% under a fixed implementation. Kernel selection, allocation boundaries, memory residency and other effects remain open hypotheses.

## The shape-guard candidate

The new `shape-guard` candidate uses the balanced profile's weight cache, two GPU slots per family and selective checkpointing. For fewer than 4,096 image tokens it keeps the original last 16 single blocks on CPU activation offload. At or above that threshold it moves checkpoint activation handling for all 24 single blocks to the CPU. The choice is made before the model forward, and restored on the next smaller batch. No cropping, padding, precision, rank or resolution changes are requested.

At 4,608 tokens and width 4,096, one BF16 hidden state occupies 36 MiB for batch size one. Eight more such states represent roughly **288 MiB** of potential placement change. Actual peak memory depends on tensor lifetimes and other allocations. Extra transfers and RAM pressure can make the candidate slower. It competes against the existing profiles before selection.

**The [paired trials](gpu-study.md) found a slowdown with shape-guard.** Recovering half of the 29.86-second average cluster gap on those 24 steps, with no change elsewhere, would save about 1.25 hours over 2,000 steps. Closing the entire observed gap would save 2.50 hours. These are sensitivity calculations.

## A controlled test

1. Install the package and prepare one cached image dataset with batch size 1 using the [setup guide](setup.md). Set `probe_sampling = "coverage"` in the recipe. Use a fresh run directory and an idle GPU.
2. Run the paired probe below. It uses one shared disk cache, fixes the weight layout and checks the resolution order. It retains the measurements and clears only its disposable cache.
3. Repeat with `--reverse` in a new directory. Compare per-resolution timing, torch allocation peaks, host waits, running-loss divergence and the 112-weight audit. Look for an improvement across both orders. A single pair is exploratory.

```powershell
weightstream compare --axis activations --config local.toml --trial-steps 12
```

`comparison.json` reports the baseline and candidate means, per-resolution seconds and maximum absolute difference in running loss. Each `result.json` contains the shape order, measured peak allocation per bucket and number of guarded forwards. Inspect `steps.csv` for reserved memory and I/O counters. A close running loss does not prove equal output quality.

Coverage mode visits every resolution in disposable trials, twice when the step budget allows, then fills remaining slots according to the observed batch mix. The score is a weighted mean using each resolution's share of the training batches. A real training launch keeps the upstream sampler. Use `probe_sampling = "natural"` to keep upstream sampling for probes too.

### Reproduce the historical analysis without a GPU

```console
python benchmarks/analyze_shapes.py
python benchmarks/plot_shapes.py
```
