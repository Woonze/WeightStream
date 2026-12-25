# Pause & Resume

[Setup](setup.md) · [Architecture](architecture.md) · [По-русски](../README.ru.md#пауза-и-продолжение)

**Available in 0.1.0.** A planned pause after step 200 exports an inference LoRA, saves the training state and exits the GPU worker. On resume the first optimizer update is **201**. A 2,000-step recipe still finishes at 2,000.

## A test break at step 200

Use a fresh work directory and the [pinned Musubi revision](setup.md). From a calibrated 0.1.0 environment run

```powershell
weightstream train --config local.toml --pause-at 200
```

If training already started with this version, run **one** of these commands in a second terminal using the same recipe. The latest pending request replaces the previous target. A request received too late for a boundary takes effect at the next available one.

```powershell
# After the next completed update
weightstream pause --config local.toml

# Or after a future absolute step
weightstream pause --config local.toml --at 200
```

Check progress in the second terminal.

```powershell
weightstream status --config local.toml
weightstream status --config local.toml --json
```

| Phase | Meaning |
| --- | --- |
| `starting` or `running` | Training owns the session. A pending request is read at the next step boundary. |
| `saving` | Checkpoint in progress. Keep the trainer open. |
| `exiting` | The worker verified the snapshot and is shutting down. |
| **`paused`** | The worker has exited. The launcher verified the published files. Its CUDA context has been released. Other programs can still occupy VRAM. |
| `completed` | The job finished. The last step always finishes normally. |
| `failed` or `interrupted` | Inspect the console and job folder. Resume requires a verified snapshot for the last recorded step. |

**Wait for `paused`.** Copy the printed `adapter.safetensors` into the inference tool's LoRA directory, preferably with a step-specific name. Leave the entire original snapshot intact. Unload the test model and close inference processes that hold VRAM. From the same environment run

```powershell
weightstream resume --config local.toml
```

To schedule a second break, use `weightstream resume --config local.toml --pause-at 400` instead. Each continuation has a new `training/continue-<id>/` folder with separate logs, regular exports and absolute step numbers. The first update of each process is excluded from throughput measurements.

## What survives a restart

- The worker waits for the optimizer, scheduler, gradient clearing and progress callback. It also lets a scheduled Musubi export finish first.
- Musubi's model hooks and [Accelerate checkpointing](https://huggingface.co/docs/accelerate/usage_guides/checkpoint) save the trainable model, optimizer and scheduler. The frozen backbone is reloaded from the original path.
- WeightStream records the epoch, consumed batches, running loss, Accelerate step and Python, NumPy, CPU, CUDA and sampler randomness. It reconstructs the shuffled iterator including the prefetched batch, then restores the post-update random state. Earlier batches in the current epoch may be read again. They receive no gradient updates.
- The worker stages files under `training/.saving-*`, checks the required files, flushes writes, computes SHA-256 digests and renames the directory to `training/pause-<step>-<id>`. The parent validates again after worker exit. `run.json` points to the latest snapshot. Keep the original recipe, work directory, calibration, model, VAE and cached inputs.
- Each pause retains a separate snapshot. Budget at least 1,100 MiB per pause in addition to remaining ordinary exports for the example rank. This is a planning allowance. Actual file sizes vary. A failed snapshot normally leaves training running with `pause_error`. Correct the problem and request another pause.

## Boundaries and verification

Use only trusted local state. Resume loads native training files. Hashes detect accidental changes and cannot authenticate a folder supplied by someone else. The checks cover snapshot files, recipe and calibration, package versions, cache paths, order, sizes and modification times. Large model and cache inputs are identified by metadata. Keep their contents unchanged.

This integration supports the pinned Musubi loop, one process, one GPU, zero loader workers and one optimizer update per batch. It checks the loop source before launch and installs the cursor hooks only inside the private worker. It cannot attach to older jobs or turn an ordinary LoRA export into an optimizer checkpoint. Closing the terminal, Ctrl+C and power loss skip the cooperative pause protocol. The launcher refuses an implicit rollback to a stale snapshot.

## Local checks on an RTX 4060

The integration test compares an uninterrupted 14-step sequence with restarts at steps 3, 5, 11 and 13, including an epoch boundary. It checks each batch ID, target, running loss, learning rate, step counter and a digest over parameters and live optimizer buffers. Both the CPU AdamW and CUDA BF16 AdamW8bit tests matched at all 14 steps on the reference machine. The CUDA case checks for actual 8-bit moment storage. It needs an idle GPU, PyTorch with CUDA support, Accelerate, bitsandbytes, NumPy and safetensors. Use a temporary drive with sufficient free space for the pause reserve.

```powershell
python tests/accelerate_roundtrip.py
python tests/accelerate_roundtrip.py --cuda
```

The installed wheel was also tested on the full Klein Base 9B model with 80 cached batches, rank 32, BF16, AdamW8bit, a constant learning rate of 0.0001, and seed 42. A four-step run paused after step 2. The snapshot occupied 792.84 MiB. The launcher reported `paused` with 7,253 MiB of free VRAM. A separate process exercised all 112 LoRA modules on synthetic CUDA inputs during the break. Resume ran steps 3 and 4. All three workers, including the independent four-step control, checked all 112 streamed matrices against the source bytes.

The 336 tensors in the pause export matched the training weights exactly. An independent reload of the saved AdamW8bit state on CUDA preserved all 1,344 tensor buffers across 224 parameters. The optimizer step and scheduler position were both 2. The effective learning rate was unchanged.

| Step | Resolution | Split run, running loss | Continuous run, running loss |
| --- | --- | ---: | ---: |
| 1 | 832 × 1248 | 0.636763513 | 0.636763513 |
| 2 | 912 × 1136 | 0.602588713 | 0.602570981 |
| 3 | 912 × 1136 | 0.677050829 | 0.677036405 |
| 4 | 912 × 1136 | 0.635968223 | 0.635982528 |

**The two full-model runs did not produce identical final adapters.** The first loss difference was already present at step 2, before saving. The maximum absolute difference in the final adapter values was 0.00060328. The relative L2 differences for the up and down projections were 22.16% and 0.66% respectively. The up projection weights are small this early in training. The experiment cannot isolate how much variation the restart added. No inference-quality or long-run equivalence claim follows from these checks.
