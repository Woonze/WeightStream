# What should we optimize next?

[Overview](../README.md) · [Prototype timings](research.md) · [Implementation](../src/weightstream/locality.py)

**Prototype decision** · Keep the C decoders and Python orchestration. Place packed blocks according to the GPU ring traversal. The [later RTX 4060 trials](gpu-study.md) include end-to-end step timings and a separate allocator experiment.

## 1. Find the idle intervals

The archived RTX 4060 prototype run includes 504 consecutive intervals of roughly 0.5 seconds over steps 2–10. [The sanitized trace](../benchmarks/intervals.csv) contains interval duration, process read deltas, GPU utilization and total CPU utilization. Each row uses the utilization sample at the end of the interval. Boundaries use the nearest sample to each step timestamp. The script reconciles every step against the [original aggregate read counters](../benchmarks/io.csv).

| Process read rate | Intervals | Mean GPU use | Mean CPU use |
| --- | ---: | ---: | ---: |
| Below 160 MiB/s | 250 | 92.92% | 16.27% |
| At least 160 MiB/s | 254 | 37.26% | 17.69% |

Changing the split to 80 or 320 MiB/s leaves a large gap. These samples include a slow step. They reflect concurrent activity and the model's alternating phases. They cannot identify causal stall time. Low average CPU utilization can still hide a saturated thread.

## 2. Follow the blocks

The reference profile retains 3 double and 19 single blocks in RAM. Each GPU ring holds two blocks at a direction change. After warm-up, forward starts loading at rank 2 and backward starts at rank N−3. An interior block absent from RAM is read twice, an edge block once.

| Reference profile | Double block indices | Single block indices |
| --- | --- | --- |
| Read twice per step | 2 | 2 |
| Read once per step | 0, 1, 6, 7 | 0, 1, 22, 23 |
| Packed in the old cache but already in RAM | — | 7, 12, 17 |
| Needed on disk but missing from the old cache | 1, 7 | 23 |

The new policy sorts by visits per block in the first eligible streaming profile. Ties use total visits across the calibration candidates. A single shared cache also serves other profiles when space allows. It can contain extra blocks beyond those required by the reference profile. Blocks that do not fit remain available from the source.

### Traffic model

The historical file packed 5,408 MiB into 4,256,374,784 bytes. The dense RAM codec stored approximately 10,400 MiB in 7,337 MiB. Applying these aggregate ratios to a single profile gives the following **estimates**.

| Policy | File for reference profile | Modeled weight reads / step | Change |
| --- | ---: | ---: | ---: |
| legacy | 4,059 MiB | 6,139 MiB | baseline |
| reordered | 4,684 MiB | 5,620 MiB | −8.45% |
| adaptive | 4,402 MiB | 5,283 MiB | −13.95% |

The historical process counter averaged 6,395 MiB per step, about 256 MiB higher than the modeled baseline. Padding, unmodeled reads and prefetch behavior require runtime counters to separate. Dense ratios can differ between blocks. The model omits setup, CPU decode cost, staging, overlap and CUDA computation. **The percentages here measure bytes.** See the [paired GPU measurements](gpu-study.md) for timings.

### Scaled replay

A 5 MiB synthetic fixture keeps the 8+24 block topology and shrinks each span by 3,328×. All blocks have deterministic synthetic BF16 patterns and distinct tags. The test visits every cold block, checks CRCs and decodes each packed access. All outputs matched the source bytes. Alignment and exponent distribution differ from the actual checkpoint.

| Policy | Payload requested per simulated step | Reduction |
| --- | ---: | ---: |
| legacy | 1,986,560 bytes | — |
| reordered | 1,843,200 bytes | 7.22% |
| adaptive | 1,671,168 bytes | 15.88% |

## 3. Is the task queue expensive?

The isolated queue probe dispatches 3,592 tiny native decoder calls in groups of up to four. This approximates the number of tasks for 68 single-block equivalents plus alignment tails. It uses 4 KiB outputs and no disk reads. The test compares serial and pooled wall times over five repetitions after warm-up.

Two local runs measured median differences of 67.89 ms and 62.74 ms. A historical dense training step took around 25 seconds. The scale of the queue result gives little reason to move this component alone to Rust. The test omits tensor views, the real CUDA stream, large transfers, worker contention and read-ahead. It neither benchmarks Rust nor bounds its possible benefit.

## Reproduce locally

After installing the package, run these from the repository root.

```console
python benchmarks/profile_io.py
python benchmarks/replay_cache.py
python -m unittest discover -s tests -v
```

The first script only needs Python. The replay needs the local C toolchain. Neither runs training.

## Measure the real effect on an idle GPU

Use the [setup guide](setup.md), a new work directory and a prepared dataset. Run `weightstream plan` first. The comparison command launches two **real GPU probes**. It fixes the profile, model, input data, seed, rank, optimizer and timed step count. It requires the output reserve plus 5,500 MiB for one disposable disk cache. Each cache is discarded before preparing the next. Reports remain local. The comparison produces no training selection.

```powershell
weightstream compare --config local.toml --profile balanced --trial-steps 12
```

Repeat with a new `work_dir` and `--reverse`. Match the profile fields in both reports and keep all stalls. Compare `comparison.json`, the two `steps.csv` files and the first-forward matrix checks. The reported throughput ratio is the mean legacy step time divided by the mean adaptive step time. Cache build time is reported separately. Both runs must succeed before the command reports a ratio.

| Counter | Meaning |
| --- | --- |
| `raw_mib`, `packed_mib` | Requested source and packed payload, including scheduled read-ahead |
| `io_wait_s` | Copy thread waiting for read or decode futures |
| `host_wait_s` | Wall time in the upstream block wait on the host |
| `submit_s` | Wall time around task dispatch and buffer preparation |
| `prefetch_resets` | Times queued windows missed the requested block |

The worker reports changes between synchronized step boundaries. It excludes the first step from the means. Counters can overlap and cross boundaries. Do not sum them to estimate total step time. Compare host waits to changes in wall time. Reconsider a native scheduler if dispatch or synchronization repeatedly dominates the critical path across machines.
