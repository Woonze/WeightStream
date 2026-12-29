"""Conditioning cache adapter for the optional Qwen3-TTS 12 Hz Base package."""

from importlib.metadata import version

from .voice import PromptCache, prompt_key


def prepare_icl(
    net,
    directory,
    source_sha256,
    transcript,
    model_revision,
    audio_loader,
    *,
    recipe,
    refresh=False,
):
    """Return (prompt, cache_hit, payload_bytes) on the model's device.

    The caller verifies the source digest before every call. audio_loader must
    return (mono float32 samples, sample rate). Change recipe when preprocessing,
    dtype, device class or attention implementation changes. No target is stored.
    """
    import torch
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
    from safetensors import SafetensorError
    from safetensors.torch import load, save

    if not recipe.strip():
        raise ValueError("Missing ICL recipe")
    versions = [
        str(torch.__version__),
        *(version(k) for k in ("qwen-tts", "transformers", "librosa")),
    ]
    key = prompt_key(
        source_sha256=source_sha256,
        transcript=transcript,
        model=model_revision,
        recipe="|".join(["icl-v1", recipe, *versions]),
    )
    cache = PromptCache(directory)
    raw = None if refresh else cache.get(key)
    if raw is not None:
        try:
            tensors = load(raw)
            code, emb = tensors["code"], tensors["speaker"]
            if (
                code.ndim != 2
                or code.shape[1] != 16
                or not 1 <= len(code) <= 500
                or code.dtype not in (torch.int32, torch.int64)
                or emb.ndim != 1
                or emb.numel() != net.model.config.speaker_encoder_config.enc_dim
                or not emb.is_floating_point()
                or not torch.isfinite(emb).all()
            ):
                raise ValueError("Incompatible voice prompt")
        except (ValueError, KeyError, SafetensorError):
            pass
        else:
            item = VoiceClonePromptItem(
                ref_code=code.to(net.model.device),
                ref_spk_embedding=emb.to(net.model.device),
                x_vector_only_mode=False,
                icl_mode=True,
                ref_text=transcript,
            )
            return [item], True, len(raw)
    items = net.create_voice_clone_prompt(
        ref_audio=audio_loader(), ref_text=transcript, x_vector_only_mode=False
    )
    (item,) = items
    raw = save(
        {
            "code": item.ref_code.detach().cpu().contiguous(),
            "speaker": item.ref_spk_embedding.detach().cpu().contiguous(),
        }
    )
    cache.put(key, raw)
    return items, False, len(raw)
