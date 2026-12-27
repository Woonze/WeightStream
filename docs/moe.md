# Qwen expert caching on a single 8 GiB GPU

[Русский](moe.ru.md) · [Raw results](../benchmarks/moe_runs.json) · [Recalculate](../benchmarks/analyze_moe.py) · [C++ reader](../src/weightstream/native/ws_moe.hpp)

Two long writing requests produced 2,658 output tokens. Weighted decode rose from **2.973 to 5.517 tokens/s** on one RTX 4060. The visible responses matched byte for byte at temperature zero. Both runs used the same GGUF, 32,768-token context, F16 KV, one slot and a reasoning budget of 1,024. The physical machine had an i5-12400F, 16 GiB RAM and a SATA SSD. This is a paired observation with changing background load. It is not a general speed guarantee.

| Private workload | Input / output | Stock decode | WS decode | First visible text, seconds | Request, seconds |
|---|---:|---:|---:|---:|---:|
| Six-shot street scene | 2,296 / 1,349 | 2.987 | 5.519 | 446.8 → 250.0 | 522.76 → 296.15 |
| Eight-shot dialogue | 281 / 1,309 | 2.959 | 5.516 | 374.3 → 213.4 | 460.49 → 258.74 |
| Both | 2,577 / 2,658 | **2.973** | **5.517** | | **983.25 → 554.89** |

## Install on a separate checkout

The wheel contains a source adapter. You build the server locally. Keep a working stock server for comparison. The adapter checks the normalized SHA-256 of the target source in [llama.cpp b13735](https://github.com/ggml-org/llama.cpp/tree/b13735). Other revisions are rejected. Use a developer shell with CMake, Git, Python 3.11+, a C++17 compiler and CUDA toolkit. From the WeightStream source tree run the following in PowerShell.

```powershell
python -m pip install .
git clone --branch b13735 --depth 1 https://github.com/ggml-org/llama.cpp.git ../llama-ws
weightstream-llama ../llama-ws
weightstream-llama ../llama-ws --apply
cmake -S ../llama-ws -B ../llama-ws/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build ../llama-ws/build --config Release --target llama-server --parallel 2
```

Choose the built executable and point the model variable at your local file. Single-configuration generators may place the program directly in build/bin. Start with a low host limit if memory is tight.

```powershell
$server = "../llama-ws/build/bin/Release/llama-server.exe"
$model = "D:/models/Huihui-Qwen3.6-35B-A3B-abliterated.Q4_K_M.gguf"
$env:LLAMA_MOE_CACHE_DIRECT_IO = "1"
$env:WEIGHTSTREAM_HOST_MIB = "4096"
$env:WEIGHTSTREAM_EVICT = "1"
& $server -m $model --host 127.0.0.1 --port 19365 --offline --moe-cache-fit --fit-target 352 -lm mmap --no-repack -c 32768 -np 1 -t 6 -fa on -ub 2048 -b 2048 --cache-prompt --cache-idle-slots --cache-ram 512 --ctx-checkpoints 4 --reasoning-budget 1024
```

Look for direct I/O and increasing `WS: lookups` counters. A zero host limit disables caching. To verify hits, set `$env:WEIGHTSTREAM_CHECK="1"` before launching. Each hit then reads the source again and compares the bytes. A mismatch falls back to the file data. Unset the variable before timing with `Remove-Item Env:WEIGHTSTREAM_CHECK`. The two flags CHECK and EVICT are enabled by presence, including a value of 0. Use a new shell to reset environment settings. Return to your stock binary at any time.

## Mechanism and limits

The model routes each token to eight of 256 experts per layer over 40 layers. The 18.16 GiB expert set exceeds available VRAM. [Upstream](https://github.com/ggml-org/llama.cpp/blob/b13735/docs/moe-cache.md) already manages GPU residency and direct reads. During small batches the adapter saves evicted device slices in an eight-way host cache before overwriting a slot. Each key is an immutable mapped address and exact payload length within one reader. A hit copies the bytes into the regular upload buffer and removes that entry from the exclusive tier. An unknown range, failed allocation or disabled cache uses the original read path. No expert is skipped. GGUF quantization and routing are unchanged.

The RAM budget is checked every 128 upload groups and is capped at 4,096 MiB. The controller targets roughly 1.1–1.25 GiB of available system RAM, subject to OS activity. In the fast run the minimum observed during the second script was 1,267 MiB. At 1,044 MiB during the subsequent short check, there was little headroom. Avoid competing GPU workloads. Other architectures, transformed mappings, multiple devices, full-context occupancy and other operating systems have no GPU validation here. CPU tests in CI do not replace a real paired GPU run.

## Evidence and controls

- The target was Huihui Qwen3.6-35B-A3B Q4_K_M, SHA-256 `fbaa4eb3e2365abffd495c5efa7df88c2b2a5088ba32cd2895973d130991e92b`. Native measurements used a rebuilt llama component with the same b13735 server, CUDA and ggml binaries. The public adapter embeds the hooks in a separate checkout for rebuilds.
- Stock ref2 used `-lm auto --fit-target 640` with 8,547 MiB available at launch and 2,634 MiB pinned. Full4 used mmap and margin 352 with 7,588 MiB available. The VRAM cache rose from 3,793 to 4,080 MiB. This compares two complete configurations. It does not isolate a single code change. A lower-memory stock run measured 2.07 tokens/s and was excluded from the headline comparison.
- Requests used seed 72814, temperature zero, no prompt reuse and thinking enabled. Output limits were 1,792 and 2,048. A separate five-field JSON check disabled thinking and used a 96-token limit. Server startup took 25.21 and 21.14 s and is excluded. The weighted rate divides summed output tokens minus one per reply by summed decode seconds (893.317 and 481.381). Timing includes reasoning. The five-field check passed. The visible text hashes matched on both scripts, including a missing time constraint and a line spoken during a silent beat. This checks preservation of output, not factual accuracy.
- Estimated process read volume fell from 97.5 to 44.9 MiB per generated interval. Windows process I/O counters were sampled approximately every two seconds. System disk totals are separate. A read request may be served without disk access.
- The [ledger](../benchmarks/moe_runs.json) includes 25 launches, 18 length-limited screens, 12 completed responses and two startup failures. Prompts, answers, internal reasoning, token routes and machine paths stay private. Short screens usually end inside reasoning. The SHA-256 fields compare completed visible output only. `python benchmarks/analyze_moe.py` reproduces the summary from the ledger. Repeat with your own fixed prompts, a fresh server per profile, the same request order, and compare the actual UTF-8 output.
- Last periodic samples from three verification jobs recorded 12,389 + 18,190 + 13,016 successful byte comparisons and zero mismatches. The last job used the buffer reuse variant. The saved byte counter in verification mode is hypothetical. [Native tests](../tests/moe_cache.cpp) exercise eight threads, 25,600 comparisons, skew, bounds, failed reads, eviction, low-memory reset and 600 repeated misses. CI also checks the ledger and rejection of unsupported sources.

## Experiments that informed the settings

| Short screen | Tokens/s | Interpretation |
|---|---:|---|
| 3,793 / 4,080 MiB GPU cache | 2.08 / 2.60 | Available host memory changed too |
| n-gram | 2.41 | No proposed tokens |
| CPU share 25% | 1.78 | 425 MiB RAM minimum |
| DFlash / MTP | 0.93 / 1.96 | Accepted 115/215 and 98/122 proposals |
| DFlash / MTP, batch 512 on dialogue | 1.76 / 1.94 | Same-build control 2.45 |
| MTP with RAM cache on dialogue | 2.64 | 74/84 proposals accepted |
| Automatic host pinning, wider GPU cache | 3.39 | 2,202 MiB pinned |
| Batch 512 on street scene | 2.50 | Prefill took 118 s |
| Cache incoming reads / cache evictions | 3.20 / 4.22 | 192 generated tokens, 3,584 MiB limit |
| Evictions, 4,096 MiB | 3.84 | Short ranking reversed on full text |

The 3,584 MiB setting delivered 4.87 tokens/s on the complete street scene versus 5.52 at 4,096 MiB. Its prefill overlapped build activity. Route replay estimated roughly 132 → 122 MiB/token after widening the GPU cache alone. Shifting 150–300 MiB between expert groups showed little benefit. The alternate buffer pool crashed during warmup twice due to scoring an empty entry with zero visits. After a fix and regression test it averaged 5.186 tokens/s. The pool is excluded from the default build. It can be exercised separately with the WS_REUSE compile definition.

The [upstream draft modules](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/tree/52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a) consumed memory needed for expert residency. Draft acceptance alone did not predict end-to-end speed. All measurements here cover one model and one computer.
