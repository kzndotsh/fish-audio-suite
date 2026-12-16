"""Smart Turn's front end: Whisper log-mel features computed with numpy alone."""

from __future__ import annotations

import numpy as np

from fish_audio_suite_voice.asr.smart_turn import log_mel
from fish_audio_suite_voice.capture.pcm import SAMPLE_RATE


def test_features_have_the_models_shape_and_hear_only_the_last_eight_seconds() -> None:
    rng = np.random.default_rng(0)
    tone = (8000 * np.sin(2 * np.pi * 220 * np.arange(8 * SAMPLE_RATE) / SAMPLE_RATE)).astype("<i2")
    noise = rng.integers(-3000, 3000, 2 * SAMPLE_RATE).astype("<i2")
    features = log_mel(noise.tobytes() + tone.tobytes())
    assert features.shape == (1, 80, 800)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    # The 2 s before the last 8 are not heard.
    np.testing.assert_allclose(features, log_mel(tone.tobytes()), atol=1e-6)


def test_a_short_turn_is_padded_with_silence_in_front() -> None:
    tone = (8000 * np.sin(2 * np.pi * 220 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype("<i2")
    features = log_mel(tone.tobytes())
    assert features.shape == (1, 80, 800)
    # The padding is quieter than the tone at the end.
    assert features[0, :, :100].mean() < features[0, :, -100:].mean()
