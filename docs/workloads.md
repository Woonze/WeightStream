# Additional generation checks

[Main inference experiment](inference.md) · [350 additional steps](../benchmarks/inference_extra.csv) · [Strength sweep](../benchmarks/strength_timing.csv) · [Previous checkpoint study](panel.md)

These runs explored image consistency, scheduler cost, application overhead and throughput on one Windows PC. Workloads, available memory, encoder reuse and concurrent applications varied. Only the four configurations in the main experiment used the same single-image control. Prompt text, references, user paths, images, model weights and private application settings are excluded.

## Checkpoint and strength

The earlier [2,000-update study](panel.md) compared checkpoints 800, 1200, 1600 and 2000. One reviewer selected 1600 on three scenes. A subsequent strength sweep rendered 12 images in one pass with checkpoint 1600 at 0.70, 0.85 and 1.00. The same seed and text were used across strengths within each of four scenes. Labels were shuffled separately per scene. All 12 outputs were distinct. The reviewer picked 0.70 for a close portrait, a seated indoor scene and a night flash image, and 1.00 for a full-length outdoor scene. The 50 shared denoising iterations took 4,163.546 seconds. Loading and decoding are excluded.

These are subjective single-seed comparisons. One strength need not preserve both a close face and full-body proportions best. The engineering control used 0.70 throughout, including for the outdoor scene.

## Additional traces

The table reports total step time from the rounded CSV rows. Wall times include the local worker's startup, text encoding when required, model checks and PNG decoding. They exclude UI startup. A missing wall time marks an interrupted process.

| Trace | Images | Step seconds | Worker wall seconds | Interpretation |
|---|---:|---:|---:|---|
| prefetch | 1 | 1493.697 | 1635.725 | Alternating forward and training-style lookahead. Disk traffic from a concurrent download affected the result. |
| style_sweep | 8 | 5408.851 | 5943.937 | First batch, heavy contention. The reference row matched the original PNG exactly. |
| node_first | 1 | 1528.249 | 1715.543 | Initial private ComfyUI wrapper, partial cache. |
| node_updated | 1 | 670.673 | 774.461 | Updated wrapper with a full cache. Its RGB pixels matched the reference. |
| resumed_large | 1 | 1510.049 | — | 1024 × 1280. First three steps saved, then resumed with GPU residency reduced from three blocks to one. |
| scenes | 8 | 2692.417 | 2866.151 | Three scenes, three exact reference PNG matches. Includes 62.55 s of text encoding in wall time. |
| heun_pair | 2 | 1553.542 | 1673.192 | Two prompts, 50 Heun steps, 99 evaluations per branch. |

Eight outputs in the scenes run averaged **358.27 seconds per image**. This measures throughput. All eight results arrive after the batch finishes. The first batch and second batch used different prompts and memory conditions. Their time ratio cannot isolate a software improvement. The higher-resolution run also changed the noise field and framing. Its partial attempts are combined only in the step table. The mid-image restart came from the private worker. Training pause and resume use a [separate protocol](pause.md).

## Sampler and lighting checks

- The style sweep compared CFG 2.5, 3, 3.5 and 4 at 50 Euler steps. A separate three-row test held the trigger text fixed while varying a smartphone-style adapter from 0 to 0.2 to 0.4. The remaining row changed the light and texture description at CFG 3. The reviewer found no consistent reason to add the style adapter on this example.
- Two Heun images at CFG 3 were compared with the corresponding Euler prompts. The backlit example had more visible flyaway hairs and cheek texture. The difference was smaller for the ordinary portrait. Euler used 50 evaluations per branch. Heun used a second evaluation on every interval except the last.
- Indoor and outdoor scenes included both a CFG-only change and a second text change at fixed CFG 3. The indoor example showed distinct light bands on fabric. The outdoor example also changed gaze and apparent face shape. The night scene changed both CFG and wording together. None of these observations establish an objective quality gain from the cache.

## Application timings

The ComfyUI trials used a local 0.46.0 server and an isolated runner. Values below are measured from queue submission to the polling client's completion, rounded to the nearest second. Server startup is excluded. The isolated wrapper unloaded other ComfyUI models and ran WeightStream in its own Python environment. The reference task could reuse text embeddings. Native ComfyUI used its own encoders, runtime and precision policy. Direct comparisons include those differences.

| Path | First session | Later session |
|---|---:|---:|
| Native ComfyUI | 23m35s | 17m31s |
| Private ComfyUI wrapper calling WeightStream | 28m38s | 12m55s |

The original integration was slower on the first single-image run. Native ComfyUI reproduced its own RGB pixels in the later session. The wrapper reproduced the standalone WeightStream reference. Cross-engine pixel equality was not required. The published package contains the streaming library, cache command and a source-based benchmark. The workstation-specific ComfyUI nodes, alternate model integrations and private recovery logic remain outside this release.

## Context from other models

One local reference-conditioned FLUX.3 Klein Base INT8 task took 5m40s at 50 steps and one Qwen-Image 2.1 INT8 task took 20m26s at 40 steps in WanGP. A text-only Krea 2 RAW FP8 scaled task took 14m57s at 52 steps in ComfyUI. The reviewer saw good fine texture in the Qwen example, a change in facial shape in the FLUX.3 example, and softer skin and clipped highlights in the Krea example. These tasks used different models and conditioning. None loaded the Klein 9B LoRA. They are context for the local workflow, unsuitable for ranking WeightStream or subject fidelity.
