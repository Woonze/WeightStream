# From a file offset to a CUDA tensor

The [inference path](inference.md#placement-and-safeguards) shares the file reader, alignment checks and native codecs. Its forward-only schedule can keep immutable single blocks on the GPU. Each pending request is keyed by the aligned span start and the offset within that span, so a shared 4 KiB sector cannot merge two requests from different spans.

[Pause & Resume](pause.md) separates the CPU launcher from the CUDA worker. The launcher retains ownership of a work directory until the child exits. A new process reconstructs the stream from the same model and profile, then restores training state and the data cursor. Compressed blocks and device pointers stay outside the snapshot.

[Overview](../README.md) · [Setup](setup.md) · [Research](research.md)

```mermaid
flowchart LR
    W[BF16 safetensors] --> H[Packed host cache]
    W --> D[Optional SSD cache]
    W --> A[Read ahead]
    D --> A
    H --> S[Pinned staging]
    A --> S
    S --> R[GPU ring]
    R --> T[Musubi forward and backward]
    W -. first forward audit .-> R
```

## The lifecycle of a block

1. [Validate the file](../src/weightstream/storage.py). Read the safetensors index and check dtype, sizes, offsets and the expected 8 double and 24 single blocks. Map the source privately with `torch.from_file`. The adapter checks parameter order and layout as Musubi prepares the blocks.
2. [Choose a source](../src/weightstream/adapter.py). Reused middle blocks can stay packed in host RAM. A subset of the remainder can come from an optional packed disk file. All other reads use the original model. The first and last ring slots stay useful around a direction change, so the planner avoids spending host cache on those edges.
3. **Read ahead.** Each block family has four 32 MiB windows. Windows unbuffered reads use 4 KiB aligned addresses, file offsets and lengths. Independent reader handles avoid sharing a seek position between threads. The source and cache must be on compatible local storage.
4. **Stage and transfer.** Two pinned 32 MiB buffers alternate. A CUDA event protects the buffer until its previous transfer completes. The copy thread submits slices to the Musubi ring, skipping alignment padding. Frozen base matrices move host-to-device. Musubi manages trainable LoRA parameters and optimizer state.
5. **Audit the first forward.** Under the original tensor names, compare each streamed GPU matrix to its bytes in the file. The worker requires 64 double-block and 48 single-block matrices before accepting progress. This checks the first traversal. It does not continuously re-audit every transfer.

The adapter subclasses internal Musubi offload classes and replaces three Python callables inside the child process. The original source tree is left intact. Upstream changes can break the hooks. The fit-in-VRAM control bypasses the adapter and the streaming audit.

## Why two codecs?

BF16 has a sign bit, eight exponent bits and seven fraction bits. In these weights the exponent often falls in a narrow band. Both encoders retain the sign and every fraction bit. Unusual exponents are carried separately.

| Format | Common exponent representation | Exceptions | Where used |
| --- | --- | --- | --- |
| [codec.c](../src/weightstream/native/codec.c) | Four bits relative to 108 | 24-bit index and original exponent | Legacy and reordered disk policies, simpler host profile |
| [hot.c](../src/weightstream/native/hot.c) | Three bits relative to a sampled base of 113–116 | Per-group counts and byte pairs for position and exponent | Adaptive disk policy and denser host profiles |

The common case costs 12 or 11 bits per word before overhead. The dense format uses 256-word groups. A lookup table reconstructs four exponent fields at once. Unprofitable chunks fall back to their original bytes. Actual ratios depend on the weights.

The disk builder works in 8 MiB units, verifies compressed chunks by decoding them, pads to 4 KiB and rereads the written payload. A manifest records source size, modification time and CRC32 per padded chunk. The reader checks the CRC on access. These checks address accidental corruption. Treat the cache as private, trusted model data.

## How calibration works

[planner.py](../src/weightstream/planner.py) queries available physical RAM, CPU threads, free output space and `nvidia-smi`. Training requires Windows x64, CUDA compute capability 8.0 or above, at least 4,608 MiB available RAM and GPU utilization below 35% at screening time. These thresholds are heuristics. Free memory can change and a quiet GPU may still have another owner.

| Candidate | Free VRAM floor | Slots per family | Checkpoint activations on CPU | Host cache |
| --- | ---: | ---: | --- | --- |
| low-pressure | 5,700 MiB | 1 | All 32 blocks | 12-bit common case |
| compact | 7,030 MiB | 2 | All 32 | Dense |
| balanced | 7,030 MiB | 2 | Last 16 single blocks | Dense |
| shape-guard | 7,030 to 9,099 MiB | 2 | Last 16 single blocks, all 24 at 4,096+ image tokens | Dense |
| gpu-activations | 9,100 MiB | 2 | None | Dense |
| resident | 23,552 MiB | 0 | None | Upstream control |

**RAM.** A double block counts as two single-block units. Each streamed profile sets aside 2,700–3,900 MiB, then allocates an estimated 304 or 324 MiB per cached unit. With 10,650 MiB available, balanced requests 3 double and 19 single blocks. I/O workers are capped at four per family. Raw fallback and runtime overhead can still exceed the estimate.

**Disk.** The default output reserve is 4,620 MiB. The optional adaptive cache uses 512–5,500 MiB of available headroom as a ceiling. It packs whole spans in [priority order](cache-study.md), rolls back a partially written span if it exceeds the budget and can still use a smaller block. The legacy policy requires 5,500 MiB of headroom. Calibration builds one cache shared by the trials. The planner makes no automatic page-file, filesystem compression, power or driver changes.

**Selection.** [runner.py](../src/weightstream/runner.py) starts a separate Python process per candidate on the requested GPU UUID. [worker.py](../src/weightstream/worker.py) excludes step 1 and synchronizes CUDA before timing consecutive progress callbacks. With four timed steps the hook exits after step 5. A trainer cap of 6 steps protects against a missing hook. Production uses the requested training length.

Timeouts, failed processes, missing callbacks, missing audits and non-finite losses cannot win. Natural sampling scores every measured step equally. [Coverage sampling](shape-study.md) scores per-resolution means by dataset frequency and checks the measured shape order. Ties resolve by profile name. The selected policy stays fixed during training. The shape-guard policy switches activation placement per forward. The search is bounded and the winner may change over longer runs.

**Reuse.** The selected configuration includes a fingerprint covering WeightStream version, recipe, dataset TOML content, model and VAE size and modification time. Training checks the device UUID, resource eligibility and a host memory estimate again. The fingerprint excludes image contents, cache contents, drivers and package versions. Recalibrate in a new directory after changing any of them.
