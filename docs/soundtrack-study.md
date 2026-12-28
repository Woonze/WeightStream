# H3 with a supplied soundtrack on an 8 GiB GPU

[Raw intervals and counts](../benchmarks/video_soundtrack.json) · [Run instructions](video.md) · [CPU audit](../benchmarks/audit_video_tables.py) · [Русский](video.ru.md)

We recorded one full-length single-shot speech job with a fixed soundtrack in WanGP 22.02 on Windows, MMGP 5.3.0, RTX 4060 8 GiB and 16 GiB system memory. The task used the Ref2VA INT8 ConvRot checkpoint, one starting image, one face reference, 48 kHz stereo speech, a fixed seed, 20 Euler steps, profile 4 and a fresh conditioning cache. No step skipping, extra LoRAs or frame interpolation. The source material remains private.

## What changed

The same projection receives a different time layout when H3 conditions on the supplied waveform. For these tasks the matrix input changed from 3 × 2688 to 4 × 2688, and each block's concatenated BF16 output changed from 9 × 32256 to 12 × 32256. The output divides into six chunks of width 5376. A check against 2688 initially failed on the original cache. The corrected audit has a regression test using the real dimensions.

A mode-specific signature now separates the two schedule types. Fresh AS tasks need their own recording. The same scheduler still verifies time inputs per block. The waveform is processed by WanGP. This feature leaves the speech, transformer, steps and decoder in that application.

## Measurements

| Measurement | Result |
| --- | ---: |
| Generated frames | 294 at 24 fps, 704 × 896 |
| Process wall time | 2,764.33 s |
| Median sampled step | 98.37 s |
| Mean sampled step | 105.17 s |
| Mean process reads per interval | 28.59 GiB |
| Mean device utilization during sampled window | 90.3% |
| Peak device memory in use | 8,121 MiB |
| Minimum available host memory | 21 MiB |

A separate process sampled the device and process tree about every two seconds. Intervals run from the first observed completion line for one denoising step to the next. The trace has steps 2–19. The first step includes setup and the final progress line was labeled VAE decoding. All 20 steps recorded successfully. Wall time includes application startup, model loading, rendering and shutdown. It excludes later QA and editing. Process I/O includes cached reads. Other applications shared the machine, so neither the peak nor the 21 MiB low point measures this worker in isolation.

This was the recording run. [Follow-up on the same AS job](dialogue.md) compares ordinary and packed GPU replays. Both matched each other after decoding. The recording differed from both in RGB24. The [earlier paired trials](video.md) used shorter clips and a different time layout.

## Byte comparison and storage hypothesis

For each cache we loaded its checksummed tensors twice, once as the reference and once with the production replay path on CPU. For every step and block, the six replay outputs were joined and compared byte for byte with the recorded projection. We also counted rows identical at the same block and row position in step one, excluding the first step itself.

| Cache | Calls checked | Table file bytes | Repeated rows / total | Repeated payload bytes |
| --- | ---: | ---: | ---: | ---: |
| Earlier reference job | 1,000 | 581,328,640 | 2,850 / 9,000 | 183,859,200 |
| Supplied soundtrack | 1,000 | 775,080,960 | 5,700 / 12,000 | 367,718,400 |

Both CPU audits passed. For this soundtrack, storing the repeated rows once could avoid 47.5% of projection payload, before indexing and reconstruction overhead. This saves at most about 18.5 MiB per later step against roughly 28.6 GiB of process reads. We kept the current representation. Removing these duplicates alone offers little prospect of materially reducing wall time. The larger target remains repeated model weight transfers. This test exercises reconstruction with recorded inputs. It cannot establish the equivalence of a new GPU render.

## Visual and audio review

Two face detectors tracked the subject on all 294 frames. The native output cut to a closer view at zero-based frame 30 and altered the neckline. The edit discarded the first 30 frames, retaining 264 frames and 11.0 s of speech. For those frames, the median OpenCV SFace cosine similarity to the start image was 0.861 and the minimum was 0.790. The median of per-frame medians against four separate portraits was 0.708. These are comparison signals for one fictional subject. They are not percentages of identity or perceptual quality.

Downmixing the unedited output and original WAV to mono at 24 kHz and comparing the common interval at zero offset gave a waveform correlation of 0.999902. This measures audio retention only. Mouth opening and jaw motion were inspected against speech energy and pauses, followed by visual review. Expression and teeth visibility can affect those measurements even during silence. There is no independent phoneme-level sync score.

The final export used the matching WAV segment and H.264 CRF 9 at the original frame size. FFmpeg SSIM against the corresponding source frames was 0.995602. This only checks the additional encoding pass. The cut is a reminder that valid cached calculations can coexist with visible continuity defects.
