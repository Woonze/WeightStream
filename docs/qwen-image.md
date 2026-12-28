# Qwen-Image 2.1 on an 8 GiB GPU

[Русский](qwen-image.ru.md) · [Numeric record](../benchmarks/qwen_image.json) · [CPU audit](../benchmarks/analyze_qwen_image.py) · [Worker](../src/weightstream/qwen_image.py)

**On one Windows PC the matched 40-step runs finished 3.63× and 2.57× faster than WanGP profile 4 at its default preload.** The two-reference run also finished 2.30× faster than a separate native preload trial. One earlier two-reference attempt failed the equality check. Repeating the unmodified schedule at different times also changed the result. Reproducibility across sessions remains an open question.

## Matched full-size runs

Windows x64, RTX 4060 8 GiB, 16 GiB RAM, SATA SSD, WanGP 22.02, MMGP 5.3.0, single worker. Qwen-Image 2.1 7B INT8 ConvRot and Qwen3-VL-8B INT8 ConvRot were already the installed baseline. No change of weight format, sampler, resolution, prompt, references, step count or seed within each pair. The jobs used RGB 896 × 1120, Euler, CFG 4, 40 steps and PNG output. This experiment makes no quality comparison against BF16 weights.

| Run | Reference images | Policy | Wall, s | Median step 2–40, s | Sampled peak device use, MiB | Process reads, MiB |
|---|---:|---|---:|---:|---:|---:|
| b0 | 1 | Profile 4 | 952.640 | 22.59 | 2566 | 435556 |
| b1 | 1 | Resident | 262.547 | 5.23 | 5108 | 112549 |
| b2 | 1 | Native preload 3584, later | 720.500 | 19.33 | 5188 | 360653 |
| b3 | 1 | Resident, later | 444.188 | 9.96 | 5283 | 185613 |
| c0 | 2 | Profile 4 | 1063.984 | 25.47 | 3210 | 484847 |
| c2 | 2 | Resident repeat | 413.703 | 9.09 | 5023 | 185620 |
| c3 | 2 | Native preload 2816 | 952.407 | 22.27 | 5688 | 409991 |

Pairs b0/b1, b2/b3, c0/c2 and c0/c3 matched at every recorded step, on the returned tensor and on all decoded RGB bytes. Time includes process startup, text and image encoding, first-use overhead, hashing, sampling, VAE decoding and writing the result. Device use is sampled across the system roughly every six seconds. Read counts are the highest observed Windows process-tree read counters, including reads served from the OS cache. They are not a physical disk bandwidth measurement. Host pressure, file cache state, autotuning and background activity were not controlled. Do not treat these single timings as hardware-independent expectations.

**The closest comparison against tuned WanGP was b2/b3 at 1.62×.** These consecutive jobs both requested 3584 MiB, received 2548.92 MB of transformer preload and reported zero transformer MB pinned to reserved host memory. WanGP selected separate CFG passes in b2. The resident policy kept the predictions together for 40 steps in b3. Process reads dropped by 48.5%. The earlier b0/b1 pair and later b2/b3 pair diverged at step 1 despite the same task. The mean absolute channel difference across those sessions was 3.757 on a 0–255 scale. Ratios spanning the two sessions are excluded.

## What the worker changes

WanGP already implements joint CFG evaluation and MMGP already supports preload budgets. This is a process-local scheduling policy for those facilities. It does not replace the transformer, implement a new attention kernel or use llama.cpp expert prediction.

1. Before MMGP plans residency, reserve workspace for the live activation states. The starting heuristic reserves 3072 MiB plus 768 MiB per additional reference. Round the remaining free device memory down in 256 MiB units, limited to 100–4096 MiB. Only the denoiser budget changes. In these runs a request for 3584 or 2816 MiB produced a reported preload of 2548.92 or 1924.40 MB. MMGP decides how many complete blocks fit.
2. Keep the two existing classifier-free guidance branches together at each transformer block. A loaded block can serve the positive and negative inputs before it moves on. Both predictions are still computed. The regular heuristic can decide on separate passes. WeightStream overrides that decision for this specific pipeline and restores it on exit.
3. At each actual denoising callback, hash the full latent in its original dtype with its shape. Forward encoder and VAE progress events without hashing them. Hash the output tensor separately, then check the saved PNG pixels. The two workers must share a task and the same underlying assets.

## Controls and failures

Four-step trials are engineering probes only. The first stock/resident pair (a0/a1) took 163.688/75.828 s. The original-precision prefix experiment a2 changed the trajectory at step 2 despite storing unquantized keys and values. Reusing the prefix changes the shapes seen by the kernels. The cause of the numerical difference was not isolated. This path requires an explicit opt-in and is excluded from accepted results.

A second four-step series gave matching trajectories and RGB within that series.

| Run | Change | Wall, s |
|---|---|---:|
| d0 | Default | 149.375 |
| d1 | Native --preload 3584 | 76.594 |
| d2 | Transformer budget alone | 76.359 |
| d3 | Forced joint CFG with a 100 MiB transformer budget | 94.453 |
| d4 | Transformer budget and joint CFG | 73.265 |

The combined policy was only 1.045× as fast as native preload in this short one-reference comparison. Native preload also budgets other models. The two-reference full run had different memory behavior. A matched full native-preload trial for the one-reference case remains unmeasured.

The early and later four-step stock runs a0/d0 diverged at step 1 with matching task, reference and configuration file hashes. The first resident two-reference attempt c1 (393.500 s) differed from both c0 and c2 at step 1. It is excluded from speed claims. Original prompts, face data, input paths and image hashes stay private. The public audit checks recorded timings and equality flags. It cannot independently reconstruct or verify private images.

## Full image series

The [timing record](../benchmarks/photo_series.json) covers four scenes at two seeds each, with matched scene descriptions, model-specific reference instructions and identical output dimensions. Wall time includes worker startup. A shared seed across architectures does not imply shared noise or composition.

| Workflow | Image references | Steps | Eight outputs | Mean per output |
|---|---|---:|---:|---:|
| FLUX.2 Klein Base 9B BF16 with a trained adapter | None at inference | 50 | 2933.457 s | 366.68 s |
| Qwen-Image 2.1 INT8 ConvRot with resident policy | One for the first two, two for the rest | 40 | 3701.906 s | 462.74 s |
| FLUX.3 Image Klein Base INT8 ConvRot | Same inputs as Qwen | 50 | 2059.764 s | 257.47 s |
| Krea 2 Turbo INT8 with Identity Edit v2 | Same inputs as Qwen | 8 | 1898.252 s | 237.28 s |

FLUX.2 amortizes one job over all eight images. The other workflows each use eight independent workers in sequence. Only Qwen jobs 1 and 5 in this series have full paired controls, b1 and c2. These appear once in the totals. The other six timings report throughput only. This table cannot rank likeness or establish a speedup between architectures.

The two one-reference Qwen jobs requested the same 3584 MiB budget. MMGP logged 1874 MB of pinned transformer RAM in the first job and zero in the second. Elapsed times were 262.547 and 471.937 s. The seed also changed. In c0, c2 and c3, the logged pinned amounts were 865, 625 and 0 MB respectively. The host allocation and the schedule both varied. The measured ratios describe these complete runs. An isolated estimate of each optimization would need fixed host residency, repeated trials and randomized order.

The extra runs include an alternate Qwen prompt, a Krea prompt with one fewer reference, and a FLUX.3 precision check with 3584 MiB preload and compilation disabled. The latter took 191.875 s in INT8 and 763.594 s in BF16. Different weights produced different pixels. None of these comparisons qualifies as an exact speedup.

Four setup failures are recorded separately. An early observer treated a non-latent event as a tensor, the next trial saved JPEG, and two FLUX.3 launches failed during CUDA graph instantiation. The final observer forwards progress events and the audit expects PNG. Compilation was disabled on the affected FLUX.3 retries. The first and third entries in the FLUX.3 series used auto compilation. Every record retains its actual configuration.

## Local reproduction

Install this checkout in the Python environment used by WanGP. Use a single exported WanGP still-image task with absolute reference paths, fixed nonnegative seed, explicit steps, one sample, no LoRAs or skipping, normal Euler and the native quantized prefix cache disabled. Use one fixed config folder with PNG output and profile 4. Keep model assets and task files unchanged between runs. Give each run a new output directory. Run this from a terminal in a dedicated process.

```powershell
python -m weightstream.qwen_image stock --app D:/WanGP --task job.json --config ./cfg --output control
python -m weightstream.qwen_image native --app D:/WanGP --task job.json --config ./cfg --preload 2816 --output native
python -m weightstream.qwen_image resident --app D:/WanGP --task job.json --config ./cfg --output candidate
python -m weightstream.qwen_image_check control candidate
python -m weightstream.qwen_image_check control native
python benchmarks/analyze_qwen_image.py
```

The check requires Pillow, validates the task digest and step count, compares step hashes, output hash and decoded RGB, and returns a failing status on mismatch. The task digest covers JSON, so separately check the contents of referenced files and the selected weights. Repeat the control if equality fails and keep both logs. The worker does not overwrite the installed WanGP code. Other WanGP releases, resolutions, adapters and GPU classes require their own validation.

## FLUX.2 control

A separate eight-image FLUX.2 Klein Base 9B BF16 job used the existing WeightStream cache, 896 × 1120, 50 Euler steps and one rank-32 adapter at strength 0.70. It took 2933.457 s including 126.59 s of encoding, 2779.82 s in the render process and 27.04 s of decoding. All 112 audited matrices matched. The queue reported zero resets. The single repeated control PNG matched an earlier archived file byte for byte. There was no new paired speed measurement for this model.
