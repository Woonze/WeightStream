# Predicting expert reuse and reading selected weights early

[По-русски](forecast.ru.md) · [Measured jobs](../benchmarks/forecast_runs.json) · [Analysis](../benchmarks/analyze_forecast.py) · [0.4 baseline](moe.md)

**7.192 tokens/s pooled across two runs**, compared with 2.973 on a tuned stock server and 5.517 on v0.4. On this PC both repeats exceeded twice the stock decode rate. There is no 2× claim relative to v0.4. Identical request bodies produced byte-identical visible replies on both scripts and an extraction check. Neither the model nor the reasoning budget changed.

| Profile | Street, tok/s | Dialogue, tok/s | Combined tok/s | Read MiB/token | Total request time |
|---|---:|---:|---:|---:|---:|
| Stock ref2 | 2.99 | 2.96 | 2.973 | 97.5 | 983.25 s |
| 0.4 full4 | 5.52 | 5.52 | 5.517 | 44.9 | 554.89 s |
| 0.4 with routing trace pbase | 4.26 | 4.51 | 4.382 | 63.8 | 680.48 s |
| Scored cache and trim, no async pnopre | 6.72 | 6.81 | 6.760 | 34.2 | 468.13 s |
| Scored cache, trim and early reads pgrow | 7.76 | 6.55 | 7.114 | 34.3 | 446.25 s |
| Same settings pgrepeat | 7.35 | 7.20 | 7.272 | 35.4 | 440.05 s |

Each pair generated 1,349 and 1,309 tokens with seed 72814, temperature zero, 32K configured context, F16 KV and a budget of 1,024 reasoning tokens. Weighted decode sums the 2,656 post-first-token intervals per pair and divides by total decode time. The two fast runs used 373.353 s and 365.256 s for decode. Request time includes prefill and reasoning, excludes server startup and excludes the separate 70-token JSON check. Read volume estimates use sampled per-process counters, not physical drive traffic. See the [original experiment](moe.md#evidence-and-controls) for the model digest, first two configurations and previous limitations.

The new ledger contains 14 launches with 22 requests, including matched runs, a diagnostic trace, verification and short screens. CPU load, filesystem activity and available RAM varied. The first fast run started with 7,481 MiB available, the no-async run with 6,977 and the repeat with 6,952. RAM dipped to 890 MiB in the first fast pair. Do not treat 5,632 MiB as a recommended reservation or run multiple memory-intensive tasks at once. The historical 0.4 result is the stronger comparison. The lower traced repeat overlaps development work and is included for transparency.

### What contributed

The scored cache and memory changes accounted for most of the gain. The two read-ahead runs averaged about 6.4% more decode throughput than the single no-async run. The first dialogue was slower with read-ahead. There are too few runs to estimate an independent effect precisely. In pgrow, 36,195 of 36,204 scheduled slices were consumed by the last sample, but 27,528 still required waiting. These are counts of slices, not tokens. Each final sample includes part of the QC request.

| Dialogue screen, 256 output tokens | tok/s | Estimated read MiB/token |
|---|---:|---:|
| 0.4 eviction cache | 3.58 | 83.1 |
| New storage, eviction order only | 3.31 | 62.4 |
| Ranked by age and decayed frequency | 4.14 | 65.3 |
| Also guess the next layer | 4.53 | 60.8 |
| Also start a confirmed read early instead | 5.21 | 57.5 |
| Trim, 4 GiB cap, synchronous | 5.16 | 50.5 |
| Trim, 4 GiB cap, early read | 5.14 | 50.7 |

Only 10 of 42 speculative slices were consumed in the next-layer screen. The confirmed-read screen consumed 4,474 of 4,476. In offline replay of the first 1,300 tokens, reuse of the previous miss set for the same top-four signature predicted 6,625 misses and matched 534. At a simulated 4 GiB, FIFO estimated 36.39 MiB/token and frequency-aware retention 34.52. Live tests take precedence over estimates. Higher host residency, allocator reuse, prediction and early reads changed together. The short rankings do not identify a causal contribution.

Separate verification runs recorded **55,198 host comparisons and 6,257 staged comparisons**, with zero reported mismatches. These counters cover the last periodic log samples. Verification rereads source bytes and is excluded from throughput results. No test establishes general writing quality. Both original script mistakes remain in the matched outputs.

### Separate reasoning-budget study

The ledger also includes one follow-up launch, qbudget, with two deliberately different requests, bringing the total to 15 launches and 24 requests. We increased the reasoning budget from 1,024 to 2,048 and allowed 3,072 output tokens for both prompts. This changed the outputs by design. Neither reply enters the matched speed calculation. The street scene preserved all three required timestamps instead of zero, with the right locations. The dialogue still contained a spoken line in the required silent opening. Both hit the new reasoning cap. Requests took 446.40 and 441.20 seconds under varying background load. This is a useful diagnostic for these two prompts only. It does not isolate a quality effect of a longer budget across tasks.

## Run this profile

Use a fresh, **separate** [llama.cpp b13735 checkout](https://github.com/ggml-org/llama.cpp/tree/b13735). Python 3.11+, Git, CMake, C++17 and a compatible CUDA toolkit are required. The wheel ships the adapter source. It does not contain a server, a model or CUDA binaries. The command without `--forecast` still builds the 0.4 adapter. Both modes reject a changed source file.

```powershell
python -m pip install .
git clone --branch b13735 --depth 1 https://github.com/ggml-org/llama.cpp.git ../llama-forecast
weightstream-llama ../llama-forecast --forecast
weightstream-llama ../llama-forecast --forecast --apply
cmake -S ../llama-forecast -B ../llama-forecast/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build ../llama-forecast/build --config Release --target llama-server --parallel 2
```

Set the paths to your model and compiled program. Some generators put the executable directly under build/bin. Start in a fresh shell. The tested settings below target a single RTX 4060 with 8 GiB VRAM, an i5-12400F, 16 GiB RAM and a SATA SSD. On other machines, use your own conservative memory budget.

```powershell
$model = "D:/models/Huihui-Qwen3.6-35B-A3B-abliterated.Q4_K_M.gguf"
$server = "../llama-forecast/build/bin/Release/llama-server.exe"
$env:LLAMA_MOE_CACHE_DIRECT_IO = "1"
$env:WEIGHTSTREAM_HOST_MIB = "5632"
$env:WS_FORECAST = "1"
$env:WS_ASYNC = "2"
$env:WS_TRIM_GGUF = "1"
& $server -m $model --host 127.0.0.1 --port 19365 --offline --moe-cache-fit --fit-target 352 -lm mmap --no-repack -c 32768 -np 1 -t 6 -fa on -ub 2048 -b 2048 --cache-prompt --cache-idle-slots --cache-ram 512 --ctx-checkpoints 4 --reasoning-budget 1024
```

Check the server for `direct I/O on`, `WS:`, `AHEAD:` and, on Windows, `TRIM:`. Do not pair trimming with locked model mappings. Close the shell to reset these flags and return to the original binary. No permanent OS or GPU setting is needed.

| Option | Effect in this build |
|---|---|
| WEIGHTSTREAM_HOST_MIB | Host cap, 0 to 5,632 MiB. Default 0. Caching uses GPU evictions. The old EVICT switch is redundant here. |
| WS_FORECAST | 1 ranks pages using recency and decayed frequency. 0 orders by eviction time. |
| WS_ASYNC | 0 disables the staging thread. 1 uses an experimental previous-layer prediction. 2 starts reading the first needed slice after routing. |
| WS_TRIM_GGUF | Opt in by presence. Unset the variable entirely to disable this Windows-only step. |
| WEIGHTSTREAM_CHECK | 1 rereads the source and compares bytes. Use in a **separate** verification run. Unset for performance measurements. |

### Why these changes help

The GPU still runs normal expert selection. A layer often needs the same weights again later. The previous host cache retained eight candidates in each hash bucket. At reduced RAM limits, one bucket could reject a useful entry even when other buckets contained cold data. The [new tier](../src/weightstream/native/ws_forecast.hpp) shares a single eviction order across the reader. It ranks a candidate using the current decode tick, minus its age on its own layer clock, plus 32 times the base-two logarithm of its decayed use count, clamped to at least one before the log. This is a retention heuristic. It never replaces a selected expert or changes the model's arithmetic.

Entries are keyed by immutable source address with exact length checked on lookup. A hit removes its entry from the active tier. Reusable allocations are kept by size with at most 24 idle pages per size. They count against the budget. Shrinking discards idle buffers first. Every 128 groups of uploads the controller samples available memory and adjusts the cap in 32 MiB increments. The 1,152–1,280 MiB guard band is a target, not a reservation. The CPU queue, CUDA allocations and metadata also occupy memory.

The [async reader](../src/weightstream/native/ws_ahead.inc) stages at most one aligned slice. Mode 2 overlaps a read of an already selected expert with saving evictions. The worker must match the requested address, size, file handle and offset. A stale prediction or a failed read goes through the normal direct reader. The worker stops before closing its file handles. In check mode both host and staged hits are compared with the source. When a byte comparison fails, the original read is retained.

On Windows the [optional trim](../src/weightstream/native/ws_trim.inc) runs once on the current reader's own read-only GGUF mapping. It skips locked and nonresident pages. It invokes [VirtualUnlock](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualunlock) on unlocked spans to remove them from this process's working set. The file stays mapped and unchanged. Windows can fault those bytes in again. The eligible size logged by the adapter counts attempted spans, not guaranteed reclamation. In the first long run 1,304 MiB qualified and observed available RAM rose from 3,010 to 4,253 MiB across that call. Other OS activity can affect the difference.

### Reproduce a comparison

Start a fresh local server for each configuration. Use the same ordered set of UTF-8 prompts. Keep the sampling parameters, model, template, hardware, context, thinking budget and output limits consistent. Launch the following from the WeightStream source checkout in a second shell.

```powershell
python benchmarks/run_moe.py my-first-prompt.txt --tokens 1792
python benchmarks/run_moe.py my-second-prompt.txt --tokens 2048
python benchmarks/analyze_forecast.py
```

The client posts to loopback, disables proxies, redirects and prompt reuse, and reports timings and hashes. The local server can maintain its own logs. The analysis program reads the published ledgers. Private text, file paths and routing traces are excluded from them. Compare only completed replies at identical settings. Identical responses at temperature zero do not establish correctness on unrelated prompts or equivalence under random sampling.

To inspect local routes separately, set `LLAMA_MOE_CACHE_TRACE` to an absolute path ending in `routing.bin`, capture `server.log` in the same folder and run `python benchmarks/replay_routes.py <folder> 1300`. Use a separate diagnostic run. Tracing may change execution. This replay targets the measured b13735 Qwen 40-layer layout with 256 experts per layer. Its estimates omit prefill, alignment, warmup and the initial 96 decode tokens. The simulation tests a previous miss set as a prediction. Live mode 1 predicts selected experts from the previous layer's top four and stages a single eligible slice on a subset of layers. Their counts have different denominators.

### Limits

Native GPU measurements cover this Windows machine and this single GGUF only. The server and ggml binaries were kept at b13735. CI checks the CPU code on Windows and Linux including read errors, allocation pressure, data mismatches in the summary, deterministic byte copies and shutdown with work outstanding. The new build has no validation for multi-GPU inference, arbitrary model architectures, concurrent sessions or a fully occupied 32K context. The GPU profile and pressure policy are opt-in. The 0.4 profile remains available in a separate build.
