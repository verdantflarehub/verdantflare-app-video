"""Regression tests for FastH3 timeline audio PCM padding and latent anchoring."""
import math
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from h3_fasth3.audio_guidance import (
    AUDIO_VAE_HOP_LENGTH,
    AUDIO_VAE_SAMPLE_RATE,
    anchor_encoded_audio,
    expected_audio_ticks,
    min_timeline_samples,
    pad_timeline_pcm,
    validate_timeline_pcm,
)
from h3_fasth3.contract import resolve_timing
from h3_fasth3.errors import RuntimeErrorCode


class FakeTensor:
    def __init__(self, data, shape):
        self.data = list(data)
        self.shape = tuple(shape)
        self.ndim = len(self.shape)


def _fake_pad(tensor, pad):
    left, right = pad
    assert left == 0 and right >= 0
    return FakeTensor(tensor.data + [0.0] * right, (*tensor.shape[:-1], tensor.shape[-1] + right))


def _fake_torch():
    return ModuleType("torch"), SimpleNamespace(functional=SimpleNamespace(pad=_fake_pad))


def _resample_len_32k(length: int, orig_freq: int) -> int:
    if orig_freq == AUDIO_VAE_SAMPLE_RATE:
        return length
    divisor = math.gcd(orig_freq, AUDIO_VAE_SAMPLE_RATE)
    of, nf = orig_freq // divisor, AUDIO_VAE_SAMPLE_RATE // divisor
    return (nf * length + of - 1) // of


class FastH3TimelineAudioTests(unittest.TestCase):
    def _patch_torch(self):
        mod, nn = _fake_torch()
        mod.nn = nn
        return patch.dict(sys.modules, {"torch": mod})

    def test_175_frames_pads_trailing_silence_without_truncating_dialogue(self):
        samples = [float(i + 1) for i in range(350000)]
        audio = {"waveform": FakeTensor(samples, (1, 1, 350000)), "sample_rate": 48000}
        meta = validate_timeline_pcm(audio, 175)
        self.assertEqual(meta["expected_audio_ticks"], 292)
        self.assertEqual(meta["trailing_silence_pad_samples"], 400)
        with self._patch_torch():
            padded = pad_timeline_pcm(audio, 175)
        self.assertEqual(padded["waveform"].shape, (1, 1, 350400))
        self.assertEqual(padded["waveform"].data[:350000], samples)
        self.assertEqual(padded["waveform"].data[350000:], [0.0] * 400)
        self.assertEqual(_resample_len_32k(350400, 48000) // AUDIO_VAE_HOP_LENGTH, 292)

    def test_107_frames_needs_no_padding_and_preserves_input(self):
        audio = {"waveform": FakeTensor([0.5] * 214000, (1, 1, 214000)), "sample_rate": 48000}
        meta = validate_timeline_pcm(audio, 107)
        self.assertEqual(meta["expected_audio_ticks"], 178)
        self.assertEqual(meta["trailing_silence_pad_samples"], 0)
        with self._patch_torch():
            padded = pad_timeline_pcm(audio, 107)
        self.assertIs(padded, audio)
        self.assertEqual(_resample_len_32k(214000, 48000) // AUDIO_VAE_HOP_LENGTH, 178)

    def test_all_durations_and_sample_rates_align_to_expected_audio_ticks(self):
        for seconds in range(4, 16):
            frames = resolve_timing(seconds)["frames"]
            ticks = expected_audio_ticks(frames)
            for rate in (16000, 22050, 24000, 32000, 44100, 48000):
                base = round(frames * rate / 24)
                for delta in (-1, 0, 1):
                    samples = base + delta
                    if abs(samples * 24 - frames * rate) > 24:
                        continue
                    padded_len = max(samples, min_timeline_samples(frames, rate))
                    self.assertGreaterEqual(padded_len, samples)
                    self.assertEqual(
                        _resample_len_32k(padded_len, rate) // AUDIO_VAE_HOP_LENGTH,
                        ticks,
                        f"mismatch for s={seconds} frames={frames} rate={rate} delta={delta}",
                    )

    def test_anchor_still_rejects_mismatched_latent_length(self):
        bad = SimpleNamespace(shape=(1, 32, 2, 291), ndim=4)
        with self.assertRaisesRegex(RuntimeErrorCode, "timeline_audio_latent_length_mismatch"):
            anchor_encoded_audio([[None, {"minimax_refs": [{"kind": "audio", "audio_latent": bad}]}]], 292)


if __name__ == "__main__":
    unittest.main()
