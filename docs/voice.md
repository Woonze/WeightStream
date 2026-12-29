# Reusing a local Qwen3-TTS voice prompt

[По-русски](voice.ru.md) · [Storage](../src/weightstream/voice.py) · [ICL adapter](../src/weightstream/qwen_voice.py) · [Anonymized measurements](../benchmarks/voice_runs.json) · [CPU audit](../benchmarks/analyze_voice.py)

On a Windows RTX 4060, the median cost of preparing a reference dropped from **73.89 ms to 13.12 ms** across two warm pairs. The two repeated waveforms matched their respective fresh runs sample for sample in float32. The absolute saving was about 61 ms per warm request. A typical short line took 8.73 seconds to synthesize. Most of the time went into decoding and model startup.

## What was measured

The test used Qwen3-TTS-12Hz-1.7B-Base at the [pinned revision](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3), qwen-tts 0.1.1, Transformers 4.57.3, PyTorch 2.10.0+cu130, SDPA and BF16. The GPU had 8 GiB. Sampling used the shipped generation config and the same seed for each paired call. The text was in English. A and B are two approved original recordings of the same fictional voice. Each prompt includes acoustic tokens, a speaker embedding and the reference transcript.

1. Prepare each recording once to prime the encoder. Initial costs were 2.965 s and 0.090 s. Exclude these from the warm medians.
2. For each reference, encode again and synthesize the first line. Reset the RNG, read the prompt back and synthesize the same line. Compare SHA-256 of the native float32 samples before gain, padding or resampling. Both matched. The archive retains only the equality flags.
3. Render four more unseen lines per reference. The ten cached calls produced 32.48 seconds of audio in 85.96 seconds of inference. The aggregate real-time factor was 2.65. Peak allocated memory among those calls was 4,384 MiB. The full job took 138.80 seconds including startup, validation repeats and embedding analysis.
4. Release the worker. In a separate process, use B for a longer production line. The prompt loaded from disk in 5.31 ms. Native speech lasted 9.20 seconds and took 29.44 seconds to synthesize. End to end, the worker took 45.19 seconds. The 48 kHz stereo PCM24 master measured −23 LUFS and −9.6 dBTP. It includes quiet margins for frame alignment. The native sample rate is 24 kHz.

The dispatcher serialized the batch and the single request with image work and released CUDA between processes. The system-wide VRAM deltas were 4,737 and 4,673 MiB. These coarse samples include other applications. The caller owns admission and worker lifetime. The prompt adapter never changes model precision, sampling or speech length.

## Voice consistency

| Group | Mean cosine to three held-out recordings | Mean pairwise cosine within five lines | Mean cosine to matched Sound line |
|---|---:|---:|---:|
| Sound control | 0.97736 | 0.99026 | — |
| A | 0.97158 | 0.98509 | 0.97531 |
| B | 0.97542 | 0.98928 | 0.97875 |

The encoder came from the synthesis model. Its scores are descriptive and may favor its own outputs. They are unsuitable as identity probabilities or measures of acting. The five matched Sound lines came from one recording with requested time windows. Qwen selected its own pace. Listening at matched loudness favored B for rhythm and endings, especially in the short question. One A take left only 2 ms after the last sample above an absolute amplitude of 0.007. Inspect short endings by ear. Five lines and one long example cannot establish performance in every emotion or language.

## Integration

Use the optional adapter in an existing Qwen3-TTS environment. Keep the directory private. Hash the actual file before every lookup and verify the model revision locally. The audio loader returns mono float32 samples and their rate.

```python
import hashlib
import soundfile as sf
from weightstream.qwen_voice import prepare_icl


def prepare(net, wav, transcript, revision, private_dir):
    with open(wav, "rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()

    def audio():
        samples, rate = sf.read(wav, dtype="float32", always_2d=True)
        return samples.mean(axis=1), rate

    return prepare_icl(
        net, private_dir, digest, transcript, revision, audio,
        recipe="mono-fp32-bf16-sdpa-4060",
    )
```

Pass the returned prompt list to `generate_voice_clone(voice_clone_prompt=items, ...)`. Change the recipe when preprocessing or execution changes. The key includes the reference hash, exact reference text, revision, recipe and library versions. Target text and seed are independent of conditioning. Use `refresh=True` to force recomputation.

A private .wsp record contains a key, checksum and safetensors payload. The writer flushes a temporary file before atomic replacement. Missing, damaged or swapped records are misses. Integrity checks assume a trusted local directory. The cache contains sensitive voice features. Keep it outside repositories and shared folders.

Run `python benchmarks/analyze_voice.py` and `python -m unittest discover -s tests -p "*voice*.py"` to audit the supplied counters and cache behavior. CI exercises real tensors in its optional PyTorch job. Repeating the GPU comparison requires your own voice data. The numerical audit cannot independently verify the withheld waveforms.
