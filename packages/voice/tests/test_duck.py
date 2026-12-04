"""Ducking: a reply plays quieter while Fish judges speech over it."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from wire_helpers import FakeOutputStream, open_sounddevice_sink

from fish_audio_suite_voice.capture.aec import EchoCanceller
from fish_audio_suite_voice.config.tune import BargeTune
from fish_audio_suite_voice.tts.duck import Duck


def _pcm(value: int, count: int = 480) -> bytes:
    return np.full(count, value, dtype="<i2").tobytes()


def _samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2")


def test_at_full_volume_the_audio_is_passed_on_untouched() -> None:
    duck = Duck(12.0)
    pcm = _pcm(1000)
    assert duck.apply(pcm) is pcm
    assert not duck.lowered


def test_lowering_ramps_down_across_one_slice_then_holds() -> None:
    duck = Duck(12.0)
    duck.lower()
    assert duck.lowered
    ramp = _samples(duck.apply(_pcm(10000)))
    # From full volume at the start of the slice to 12 dB down at its end, never a step.
    assert ramp[0] == 10000
    assert ramp[-1] == pytest.approx(10000 * 10 ** (-12 / 20), abs=2)
    assert np.all(np.diff(ramp.astype(int)) <= 0)
    held = _samples(duck.apply(_pcm(10000)))
    assert np.all(held == held[0])
    assert held[0] == pytest.approx(2512, abs=2)


def test_restoring_ramps_back_up_to_full() -> None:
    duck = Duck(20.0)
    duck.lower()
    duck.apply(_pcm(8000))
    duck.restore()
    assert not duck.lowered
    ramp = _samples(duck.apply(_pcm(8000)))
    assert ramp[0] == pytest.approx(800, abs=2)
    assert ramp[-1] == 8000
    pcm = _pcm(8000)
    assert duck.apply(pcm) is pcm  # back at full, so untouched again


def test_lowering_from_another_thread_takes_effect_on_the_next_slice() -> None:
    duck = Duck(6.0)
    worker = threading.Thread(target=duck.lower)
    worker.start()
    worker.join()
    assert _samples(duck.apply(_pcm(1000)))[-1] < 1000


def test_the_sink_plays_and_taps_the_ducked_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    tapped: list[bytes] = []
    aec = EchoCanceller()
    monkeypatch.setattr(aec, "tap_playback", lambda pcm, _rate: tapped.append(pcm))
    duck = Duck(12.0)
    duck.lower()
    duck.apply(_pcm(1))  # finish the ramp, so the next slice is held low
    stream = FakeOutputStream()
    sink = open_sounddevice_sink(monkeypatch, stream, aec=aec, duck=duck)
    sink.write(_pcm(10000))
    played = b"".join(stream.written)
    assert _samples(played).max() == pytest.approx(2512, abs=2)
    # The echo canceller is told what the speaker really played.
    assert b"".join(tapped) == played


def test_the_duck_depth_is_read_and_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    assert BargeTune().duck_db == 12.0
    monkeypatch.setenv("FISH_VOICE_BARGE_DUCK_DB", "0")
    assert BargeTune.from_env().duck_db == 0.0
    with pytest.raises(ValueError, match="duck_db"):
        BargeTune(duck_db=-1.0)
    with pytest.raises(ValueError, match="duck_db"):
        BargeTune(duck_db=41.0)


def test_a_reply_is_ducked_only_with_a_judge_and_a_depth() -> None:
    from types import SimpleNamespace

    from fish_audio_suite_voice.llm import reply

    def ctx(depth: float) -> object:
        return SimpleNamespace(config=SimpleNamespace(barge=BargeTune(duck_db=depth)))

    judge = object()
    assert reply._reply_duck(ctx(12.0), None) is None  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    assert reply._reply_duck(ctx(0.0), judge) is None  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    duck = reply._reply_duck(ctx(12.0), judge)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    assert isinstance(duck, Duck)
    switch = reply._duck_switch(duck)  # pyright: ignore[reportPrivateUsage]
    assert switch is not None
    switch(True)
    assert duck.lowered
    switch(False)
    assert not duck.lowered
    assert reply._duck_switch(None) is None  # pyright: ignore[reportPrivateUsage]
