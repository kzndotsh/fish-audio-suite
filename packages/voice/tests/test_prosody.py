"""The voice cues that a speaker has finished their turn."""

from __future__ import annotations

import numpy as np

from fish_audio_suite_voice.asr.prosody import (
    FrameCues,
    ProsodyBaseline,
    frame_cues,
    judge_prosody,
)
from fish_audio_suite_voice.capture.pcm import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE

_STEP = FRAME_MS / 1000


def _frame(hz: float, amplitude: float) -> bytes:
    t = np.arange(FRAME_SAMPLES) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * hz * t)).astype("<i2").tobytes()


def _speaker() -> ProsodyBaseline:
    """A speaker heard for 6 s, moving between 160 and 240 Hz at two loudness levels."""
    baseline = ProsodyBaseline()
    for n in range(200):
        hz = 160 + 80 * (n % 5) / 4
        baseline.add(frame_cues(_frame(hz, 6000 if n % 2 else 9000), True, n * _STEP))
    return baseline


def _tail(hz: list[float], amplitude: list[float], start: float) -> list[FrameCues]:
    return [
        frame_cues(_frame(f, a), True, start + n * _STEP)
        for n, (f, a) in enumerate(zip(hz, amplitude, strict=True))
    ]


def test_a_soft_fading_falling_low_ending_has_every_cue() -> None:
    baseline = _speaker()
    count = 17
    frames = _tail(
        list(np.linspace(170, 120, count)), list(np.linspace(5000, 1200, count)), start=10.0
    )
    verdict = judge_prosody(frames, frames[-1].at, baseline)
    assert verdict is not None
    assert (verdict.present, verdict.measured) == (4, 4)
    assert verdict.p_done == 1.0
    assert verdict.move_st_s is not None
    assert verdict.move_st_s < 0


def test_a_level_ending_at_the_speakers_own_pitch_and_loudness_has_none() -> None:
    baseline = _speaker()
    frames = _tail([200.0] * 17, [9000.0] * 17, start=10.0)
    verdict = judge_prosody(frames, frames[-1].at, baseline)
    assert verdict is not None
    assert verdict.present == 0
    assert verdict.p_done == 0.0


def test_only_the_audio_before_the_pause_is_read() -> None:
    baseline = _speaker()
    before = _tail([200.0] * 17, [9000.0] * 17, start=10.0)
    after = _tail([120.0] * 5, [800.0] * 5, start=11.0)  # captured after the pause began
    verdict = judge_prosody([*before, *after], before[-1].at, baseline)
    assert verdict is not None
    assert verdict.present == 0


def test_nothing_is_judged_before_enough_of_the_speaker_is_heard() -> None:
    baseline = ProsodyBaseline()
    frames = _tail([200.0] * 17, [9000.0] * 17, start=0.0)
    for cues in frames:
        baseline.add(cues)
    assert judge_prosody(frames, frames[-1].at, baseline) is None
    assert judge_prosody([], 1.0, _speaker()) is None
