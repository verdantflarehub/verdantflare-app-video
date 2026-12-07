"""Opt-in target-timeline conditioning; never truncate approved dialogue.

This provides conditioning, not guaranteed audio preservation or lip sync.
No model imports are needed for the duration and payload checks.
"""

from .errors import RuntimeErrorCode

VIDEO_FPS = 24
AUDIO_LATENT_FPS = 40
AUDIO_VAE_SAMPLE_RATE = 32000
AUDIO_VAE_HOP_LENGTH = 800


def expected_audio_ticks(frames: int) -> int:
    return round((frames / VIDEO_FPS) * AUDIO_LATENT_FPS)


def min_timeline_samples(frames: int, sample_rate: int) -> int:
    """Minimum PCM samples at sample_rate whose 32 kHz resample covers all audio ticks."""
    target_32k = expected_audio_ticks(frames) * AUDIO_VAE_HOP_LENGTH
    return (target_32k * sample_rate + AUDIO_VAE_SAMPLE_RATE - 1) // AUDIO_VAE_SAMPLE_RATE


def validate_timeline_pcm(audio: dict, frames: int) -> dict:
    waveform = audio["waveform"]
    rate = audio["sample_rate"]
    if (type(rate) is not int or rate <= 0 or waveform.ndim != 3
            or waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2)):
        raise RuntimeErrorCode("invalid_timeline_audio")
    samples = waveform.shape[-1]
    # Compare rational durations, allowing only one PCM sample of rounding.
    if samples <= 0 or abs(samples * VIDEO_FPS - frames * rate) > VIDEO_FPS:
        raise RuntimeErrorCode("timeline_audio_duration_mismatch")
    pad_samples = max(0, min_timeline_samples(frames, rate) - samples)
    return {"sample_rate": rate, "sample_count": samples,
            "target_frames": frames, "start_frame": 0,
            "expected_audio_ticks": expected_audio_ticks(frames),
            "trailing_silence_pad_samples": pad_samples}


def pad_timeline_pcm(audio: dict, frames: int) -> dict:
    """Right-pad timeline PCM with trailing silence when the 40 Hz audio latent
    grid rounds up past the 24 FPS video frame bucket (e.g. 175 frames -> 292
    ticks) or when a valid +/-1-sample PCM falls below the 800-sample hop
    boundary at 32 kHz. Never truncates approved dialogue.
    """
    waveform = audio["waveform"]
    rate = audio["sample_rate"]
    pad_samples = min_timeline_samples(frames, rate) - waveform.shape[-1]
    if pad_samples <= 0:
        return audio
    import torch
    padded = torch.nn.functional.pad(waveform, (0, pad_samples))
    return {**audio, "waveform": padded}


def anchor_encoded_audio(conditioning: list, audio_ticks: int) -> list:
    """Reuse the already encoded standalone reference at target frame zero.

    Unlike AddGuide's default overflow behavior, reject any length mismatch.
    Copy metadata containers, preserving tensor identity and original inputs.
    """
    if not conditioning or type(audio_ticks) is not int or audio_ticks <= 0:
        raise RuntimeErrorCode("invalid_timeline_conditioning")
    result = []
    for embedding, metadata in conditioning:
        refs = metadata.get("minimax_refs", [])
        audio_refs = [ref for ref in refs if ref.get("kind") == "audio"]
        if len(audio_refs) != 1 or any(ref.get("kind") == "video_audio" for ref in refs):
            raise RuntimeErrorCode("timeline_requires_one_standalone_audio")
        encoded = audio_refs[0].get("audio_latent")
        if encoded is None or tuple(encoded.shape) != (1, 32, 2, audio_ticks):
            raise RuntimeErrorCode("timeline_audio_latent_length_mismatch")
        keyframes = list(metadata.get("minimax_keyframes", []))
        if any(k.get("audio_latent") is not None for k in keyframes):
            raise RuntimeErrorCode("conflicting_timeline_audio")
        keyframes.append({"resolved_frame_index": 0, "audio_latent": encoded})
        result.append([embedding, {**metadata, "minimax_keyframes": keyframes}])
    return result
