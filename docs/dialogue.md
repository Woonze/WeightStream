# Dialogue on an 8 GiB GPU

[Русский](dialogue.ru.md) · [Measurements](../benchmarks/video_dialogue.json) · [Recalculate](../benchmarks/analyze_dialogue.py) · [Setup](video.md)

## Which comparison passed?

**The two H3 replays matched after decoding.** Packing one step at a time reduced the observed process time by 52.06 seconds (2.60%). The cache recording itself has different RGB values from both replays. A comparison that includes that first render fails the strict pixel test.

| Same H3 task, 294 frames | Process s | Median interval s | Mean reads per interval GiB | Peak GPU MiB | Free RAM low MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Record + encode inputs | 2,764.330 | 98.37 | 28.59 | 8,121 | 21 |
| Replay, separate transfers | 2,002.620 | 91.60 | 15.51 | 7,690 | 1,755 |
| Replay, packed transfers | 1,950.562 | 89.56 | 15.52 | 7,652 | 1,656 |

Each row is one fresh process on the same PC. The earlier capture ran under much tighter memory pressure. Other programs, downloads, kernel compilation, file caching and run order affect the times. The control replay used the original adapter from `5f3f31e`. Packed replay used the updated source against the same recorded tables. No default was changed. The 2.60% is a paired observation, with no error bars. Both replays averaged 99.8% sampled GPU utilization during the measured interval. Repacking had little effect on read volume.

**Decoded check.** Each replay yielded the same 556,351,488 RGB24 bytes and 2,371,200 PCM16 bytes as the other replay. Against the recording, PCM16 matched, but all 294 frames had at least one unequal RGB sample. Absolute error averaged 3.46668 on an 8-bit channel, PSNR was 32.5393 dB and frame 184 had the largest mean error. These numbers come from decoded files. They cannot isolate the cause in the generator, its environment or the codec. A second unmodified recording under identical conditions would help isolate run-to-run variation. There is no claim of end-to-end equivalence to the record path. The earlier [124-frame test](video.md) remains a separate result.

### What changed in WeightStream

* **Reuse across compatible releases.** An early attempt to replay a 0.3.0 cache under 0.6.0 stopped at the version check. Those builds used the same worker logic for this job. The new key binds to the computation format. For old caches, the loader checks the exact legacy digest with the present model stamps, tracked source hashes, configuration, framework and GPU fields. It preserves the matching conditioning key. The AS soundtrack namespace, traversed block order, tensor checksums and bitwise time inputs are still checked. Changed prompts force fresh conditioning.
* **One group per step.** With `--stage-tables`, the CPU stacks the 50 current projections in their original dtype. A single upload serves 50 indexed views. This job packed all 20 steps, reducing requested projection uploads from 1,000 to 20. This count excludes unrelated transfers. Each step needs about 36.9 MiB of projection data on the GPU. The worker checks for an extra 128 MiB of headroom and retains the individual transfer path if a pack cannot be allocated. The option applies only to replay.
* **Two CPU checks.** Packed reconstruction matched all 1,000 stored projections in each of two real layouts (three and four input rows per block). The tests include altered bytes, wrong layouts, resource fallback and a changed schedule. A correct table audit establishes an intermediate property only.

## New takes

One spoken passage, the same source frame, a fixed numeric seed and 704 × 896 requested. Each backend uses its own scheduler, conditioning and random number stream. The new motion direction called for an uninterrupted close shot, a glance away, a small smile, a questioning look and a subtle camera move. These are artistic comparisons. Timing ratios across different models are excluded from the parity calculation.

| Take | Process s | Output frames | Start likeness | Portrait likeness | Head roll range | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H3, updated direction | 1,972.281 | 294 | 0.851 | 0.741 | 15.1° | 7,625 |
| LongCat, second portrait | 2,655.688 | 309 | 0.775 | 0.754 | 5.1° | 7,758 |
| LongCat, same studio image twice | 2,672.610 | 309 | 0.894 | 0.735 | 3.3° | 7,854 |
| LTX, motion prompt | 488.922 | 297 | 0.707 | 0.594 | 42.1° | 4,213 |
| LTX, speech prompt | 490.797 | 297 | 0.691 | 0.600 | 27.5° | 3,837 |
| LTX, speech plus native preload | 477.531 | 297 | 0.691 | 0.600 | 27.5° | 5,552 |

* **H3 Ref2VA.** A new prompt reused the AS schedule and recomputed conditioning. An unplanned cut at 1.25 s in the original was absent in the new take. Maximum frame change fell from 31.28 to 6.42. The central 90% range of head roll rose from 6.91° to 15.14°. The eyes, hair and final expression stayed convincing. The framing still moves less than a handheld phone would.
* **LongCat Avatar 1.6.** A second portrait caused the set and clothing to transform at about 1.08 s. The largest change occurred before the first window boundary. This WanGP build rejected an empty anchor. Using the studio image in both fields preserved the set, raised median similarity to the start image from 0.775 to 0.894 and reduced the largest transition from 15.05 to 6.80. Across ±6 frames around joins 93, 173 and 253, peak changes were 3.87, 3.84 and 3.05. The fixed camera, frequent blinks and narrow head movement made it less spontaneous. Lip closure during pauses was stronger. An independent listening variant advanced the supplied WAV by two frames (80 ms) without re-encoding video. The mouth/energy correlation rose from 0.208 to 0.377 over the same interior video frames. Per-phrase peaks varied. This offset is an optional edit for one take.
* **LTX-2.5.** The first prompt produced energetic head movement but the mouth stayed nearly closed through audible speech. Median aperture in speech was 0.0087. Adding the spoken lines and simplifying the acting directions brought that value to 0.2147. The result showed speech, with exaggerated eyebrows, visible identity variation and an early smile. Both instructions changed together. The trial cannot isolate the effect of quoting dialogue.

**Scene choice.** H3 gave the best balance of facial continuity and response to the story. LongCat is useful for a locked camera and mouth closures. LTX is useful for checking the pace and staging quickly. This is a review of one passage with one seed per recipe.

### Native LTX preload

The second speech run changed only the WanGP launch setting `--preload 3000` in a fresh process. WanGP reported 1,618.39 MB of transformer preload versus 881.34 MB, with the prefetch window increasing from one to two. The limit on the command line is a budget. Process reads fell from 211.27 to 204.99 GiB. Median observed first-phase intervals fell from 34.82 to 32.79 s. We observed 13.27 s less wall time (2.70%) and 1,715 MiB more peak GPU usage. Both 562,028,544 RGB24 bytes and 2,376,000 PCM16 bytes matched exactly. Only one ordered pair was tested. This is a native WanGP memory setting, included as an independent control alongside WeightStream.


## How to repeat the checks

1. Use Windows, [WanGP](https://github.com/deepbeepmeep/Wan2GP) 22.02, MMGP 5.3.0, Python 3.11, Torch 2.10.0+cu130, RTX 4060 8 GiB and 16 GiB RAM to approximate this setup. Use CLI profile 4 and local INT8 ConvRot variants. We kept scene media, voices, prompts, model weights, feature vectors and private paths outside the repository.
2. Follow the [H3 instructions](video.md) with one start frame, one portrait, 20 Euler steps, mode AS and a stereo WAV. Run record and ordinary replay. Add `--stage-tables` to a second replay with a new output directory. Check all three file pairs using `python benchmarks/verify_video.py A.mp4 B.mp4`. Compare the raw shots before trimming anything. Use `python benchmarks/audit_video_tables.py CACHE --stage-tables` to check a local cache on CPU.
3. [LongCat](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6) used eight distilled steps, DMD then OPSD, KV cache disabled, mode A, anchor KI and four 93-frame windows with 13-frame overlaps, the last window shortened. WanGP saved cumulative files of 93, 173, 253 and 309 frames. Only the complete fourth file was scored. The output was 704 × 880 at 25 fps. [LTX-2.5](https://blog.comfy.org/p/ltx-25-day-0-support-in-comfyui) used Distilled 22B, AS, one start frame, 297 frames at 24 fps and 8 + 3 steps. The first offline launch required the additional scene embedding listed under the parent preset. Both models ran through native WanGP. The WeightStream AdaLN adapter only ran on [H3](https://blog.comfy.org/p/minimax-h3-day-0-support-in-comfyui).
4. Run `python benchmarks/analyze_dialogue.py` and `python -m unittest discover -s tests -p test_dialogue.py`. These recompute summaries and validate the uploaded counters. Reproducing the exact private images requires the private inputs. Intervals use the first roughly two-second telemetry sample after each new denoising progress marker. Only complete consecutive intervals are counted, typically steps 2–19 for H3 and 2–7 within each LongCat window. Process reads are cumulative OS counters, which can include cached reads. Device memory includes other applications.
5. The local review combined full-frame and opening inspections with frame-by-frame measurements. SFace similarity is the median across four fixed reference portraits per frame, then across frames. The start image is measured separately. A pose, expression or wardrobe change can affect it. Frame change uses mean absolute adjacent grayscale differences at 352 × 448. Edge optical flow also responds to hair and clothing. MediaPipe eye and lip landmarks give head roll and lip gap divided by mouth width. Blink events use a mean eyelid score above 0.52. Speech and quiet gates use source audio RMS above −40 and below −53 dBFS. Mouth/energy correlation uses the clipped envelope `(dBFS + 43) / 21`, excluding 12 frames at each end. [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h) on mono 16 kHz audio localized three bilabial letters for seven-frame strips. Minimum gap within ±120 ms is reported separately. A permanently closed mouth can pass a closure test. These are review aids with no validated universal realism score. The source waveform comparison uses the common interval at 24 kHz mono. It measures soundtrack retention only.
