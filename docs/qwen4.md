# Qwen4 on 8 GiB of VRAM

[По-русски](qwen4.ru.md) · [Measurements](../benchmarks/qwen4_runs.json) · [Recalculate](../benchmarks/analyze_qwen4.py) · [Installation](#build-and-run) · [Windows regression test](../tests/moe_multi.cpp)

**10.34 generated tokens/s and 5 min 15 s for two writing tasks.** On this PC the tuned llama.cpp baseline took 12 min 41 s. The existing scored WeightStream cache delivered most of the speedup. This release adds an optional queue that starts several reads after the model has selected its experts.

| Profile | Runs | Decode, tokens/s | Mean time for both tasks | Estimated process reads, MiB/token |
|---|---:|---:|---:|---:|
| Tuned llama.cpp b13735 | 1 | 3.557 | 761.20 s | 97.74 |
| WeightStream 0.5.0, single read | 2 | 10.029 | 322.78 s | 21.52 |
| WeightStream 0.6.0, up to 12 concurrent reads | 2 | **10.341** | **315.27 s** | **19.83** |

The pooled decode ratio is **2.907× versus tuned stock** and **1.031× versus 0.5.0**. End-to-end request time fell 58.6% versus stock. The multi-read path lost the first comparison. Memory availability and background work varied. With two repeats and one stock run we cannot separate a 3.1% difference from run-to-run variation. Keep mode 2 available and measure on your own drive.

## Protocol and evidence

Windows x64, one RTX 4060 8 GiB, Core i5-12400F, 16 GiB RAM and a SATA SSD. The [Huihui Qwen4-35B-A3B Q4_K_M file](https://huggingface.co/mradermacher/Huihui-Qwen4-35B-A3B-abliterated-GGUF/tree/9709081ef3b8ba8c3fc5f2f9666d4e23e85d81f9) is 36,582,638,528 bytes. Its verified SHA-256 is `5b4e08625aa579b89d5b56ef6967bb037131ec41753bd4b08232e3afb9252c53`. Use the same weights across all profiles.

Each launch processed a six-shot script from 42 notes, an eight-shot dialogue and a JSON extraction, in that order. The writing prompts had 2,308 and 293 input tokens. Generation stopped naturally at 1,373 and 1,041 tokens including reasoning. The limit was 1,024 reasoning tokens, with 1,792 and 2,048 total output tokens allowed. JSON used a 96-token ceiling with thinking off. Settings were a single slot, 32,768 context, F16 KV, temperature zero, seed 72814 and no prompt reuse in the requests. Context capacity was configured, not filled.

| Order | Run | Available RAM at start, MiB | First script, tok/s | Dialogue, tok/s | Pooled, tok/s | Pair, s |
|---|---|---:|---:|---:|---:|---:|
| 1 | base4 | 6,780 | 3.655 | 3.437 | 3.56 | 761.20 |
| 2 | multi4 | 6,849 | 10.035 | 9.735 | 9.90 | 325.52 |
| 3 | ws4 | 7,687 | 10.385 | 9.747 | 10.10 | 321.11 |
| 4 | ws4b | 7,463 | 10.153 | 9.712 | 9.96 | 324.46 |
| 5 | multi4b | 7,487 | 10.839 | 10.796 | 10.82 | 305.02 |

Decode uses the sum of output token counts minus one per request, divided by total decoder seconds. Request time includes prefill. Server start and the JSON control are excluded from both figures. Time to first visible text with parallel reads was 157–164 s on the longer prompt and 93–100 s on dialogue. The short JSON task ran near 4.8 tokens/s. Process read counters were sampled approximately every two seconds and include reads outside the expert cache. The GPU and RAM minima over the two parallel runs were about 280 MiB VRAM and 819 MiB RAM free. These sampled values are not reservations.

**All eight accelerated scripts and four JSON results matched stock byte for byte.** The comparison also checks request digests, stop reasons and token counts. This covers the visible UTF-8 output on these tasks. It does not establish general model accuracy, equality of private reasoning or identical sampling at other temperatures. The public dataset contains measurements, counts and hashes. The local prompts, scripts, private reasoning, paths and models are excluded.

## How the read path works

The [model architecture](https://huggingface.co/blog/qwen4) includes a large per-layer n-gram embedding table. llama.cpp already supports reading its rows on demand. The 34.07 GiB GGUF contained 13.11 GiB of this table and 18.65 GiB of expert tensors. The logs confirmed lazy reads for the table in all Qwen4 runs. About 3,073 MiB of experts fit in the GPU cache. The existing [forecast policy](forecast.md) ranks the evicted slices retained in RAM. The optional mapping trim found 2,066 MiB of eligible pages.

1. For a single token, the router selects eight of 256 experts. The new [reader](../src/weightstream/native/ws_batch.inc) issues Win32 overlapped reads for confirmed misses while evicted GPU slots are copied into RAM. It skips resident entries and duplicate requests. A batch has at most 24 slices, three matrices per expert.
2. Each request owns an aligned buffer, an event and an OVERLAPPED structure. A worker checks source address, length, file handle, offset, aligned size and skew before atomically claiming a slot. The single-token path keeps neighboring expert slices separate so cache keys stay exact.
3. On submission failure, a short read or an unmatched request, the normal reader handles the slice. Verification mode rereads the source and keeps the file bytes on mismatch. Unclaimed I/O is drained before reuse and shutdown. Routing and weight precision are unchanged.
4. The last periodic samples recorded 86,809 and 75,303 consumed reads. In 81,169 and 70,634 cases the worker still had to wait. A useful read can still incur latency. Counters are cumulative through the final sample, not a count of all requests after it.

## Other trials

The ledger covers **11 launches and 23 requests**. Only the five matched launches above contribute to throughput.

| Run | Result |
|---|---|
| canary | Qwen3.6 compatibility check during download. 36,163 host hits and 34,609 staged reads compared without mismatch. JSON passed. The 256-token probe stopped at its cap. |
| q4verify | Qwen4 verification. 12,516 host hits and 13,845 staged reads matched the file. JSON passed. The second probe was capped at 112 tokens. |
| smoke | Local chat page returned HTML, context was 32,768 and all five JSON fields passed. |
| mtp4 | Native two-token draft MTP accepted 170 of 233 draft tokens. The 288-token probe ran at 3.85 tok/s with about 2,379 MiB budgeted for the GPU expert cache. This short cold probe is excluded from long-script comparisons. |
| director4 | Increasing reasoning to 2,048 and allowing 3,072 output tokens took 252.34 s. The first script still omitted the intended recipient. |
| storyboard4 | Naming the opening action and handoff in the prompt restored the recipient in 178.65 s. A prop continuity error remained. The prompt changed. |

Qwen4 retained all three time/location anchors and kept the opening and closing reactions silent. The earlier [Qwen3.6 study](forecast.md) missed the anchors at the same reasoning budget and introduced speech into a silent opening. These are observations on two specific tasks. The revised prompt and the larger reasoning budget are separate quality studies.

## Build and run

The Windows queue is opt-in. Use Python 3.11+, CMake, Git, a C++17 compiler and a compatible CUDA toolkit. From the WeightStream source directory, build in a **separate clean checkout**. The wheel contains the source adapter. The tests and benchmark scripts are in the source ZIP.

```powershell
python -m pip install .
git clone --branch b13735 --depth 1 https://github.com/ggml-org/llama.cpp.git ../llama-q4
weightstream-llama ../llama-q4 --multi
python benchmarks/analyze_qwen4.py --source ../llama-q4/src/llama-moe-cache.cpp
weightstream-llama ../llama-q4 --multi --apply
cmake -S ../llama-q4 -B ../llama-q4/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build ../llama-q4/build --config Release --target llama-server --parallel 2
```

The dry run verifies the original b13735 source. The optional analyzer checks the generated translation unit against the tested source, normalized to LF, without writing into the checkout. The measured PC rebuilt the llama component with MSVC and reused matching b13735 server and CUDA libraries. A full rebuild can differ in toolchain and performance. The adapter rejects other source revisions. `--multi` includes `--forecast`. The two previous build modes are unchanged.

Start in a fresh PowerShell session, adjust the two paths and leave the verification flag unset for timing. The 5,632 MiB setting is an upper bound on this PC. Choose a smaller budget when RAM is tight.

```powershell
$model = 'D:/models/Huihui-Qwen4-35B-A3B-abliterated.Q4_K_M.gguf'
$server = '../llama-q4/build/bin/Release/llama-server.exe'
$env:LLAMA_MOE_CACHE_DIRECT_IO = '1'
$env:WEIGHTSTREAM_EVICT = '1'
$env:WEIGHTSTREAM_HOST_MIB = '5632'
$env:WS_FORECAST = '1'
$env:WS_TRIM_GGUF = '1'
$env:WS_ASYNC = '3'
$env:WS_DEPTH = '12'
& $server -m $model --host 127.0.0.1 --port 19366 --offline --cors-origins localhost --ui -c 32768 -np 1 -t 6 --fit-target 416 --moe-cache-fit -lm mmap --lazy-mode on --no-repack -fa on -ctk f16 -ctv f16 -ub 2048 -b 2048 --cache-prompt --cache-idle-slots --cache-ram 512 --ctx-checkpoints 4 --reasoning-budget 1024 -lv 4
```

Look for lazy reading of `per_layer_token_embd.weight`, direct I/O, `WS:` hits and growing `MULTI:` counters after enough decode work. `WS_DEPTH` is clamped to 1–24. Mode 3 requires the Windows build above. Mode 2 restores single read-ahead. Mode 0 disables staging. Restart the server after changing the environment. Unset `WS_TRIM_GGUF` to skip working-set trimming. For full rollback stop the server, close the shell and run your original clean binary.

## Audit or repeat

```powershell
python benchmarks/analyze_qwen4.py
python -m unittest discover -s tests -p test_qwen4.py -v
cl /nologo /EHsc /std:c++17 /O2 /D_CRT_SECURE_NO_WARNINGS tests/moe_multi.cpp /Fe:multi-check.exe
.\multi-check.exe
```

The Win32 regression test issues 144 verified reads with eight consumers. It also checks duplicate suppression, queue limits, unaligned data, teardown with an outstanding request and an intentionally corrupted buffer. The **one mismatch message in that regression test** is expected. A mismatch in real inference is a failure.

Use your own UTF-8 inputs from a second shell and repeat them unchanged on each build. These calls benchmark your prompts. They cannot reproduce the original private digests. The analyzer checks the published digest ledger offline.

```powershell
python benchmarks/run_moe.py scene.txt --port 19366 --tokens 1792
python benchmarks/run_moe.py dialogue.txt --port 19366 --tokens 2048
python benchmarks/run_moe.py extraction.txt --port 19366 --tokens 96 --no-thinking
```

Run verification separately with `$env:WEIGHTSTREAM_CHECK = '1'` set before starting the server. Check that the host and queue verified counters advance and errors stay zero. Remove the flag and restart before timing.
