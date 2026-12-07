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


RATE = 16000
SLICE = 480  # 30 ms at 16 kHz


def _settled(duck: Duck) -> None:
    """Run the fade to its end, so the next slice is at the target."""
    duck.apply(_pcm(1, RATE), RATE)


def test_at_full_volume_the_audio_is_passed_on_untouched() -> None:
    duck = Duck(12.0)
    pcm = _pcm(1000)
    assert duck.apply(pcm, RATE) is pcm
    assert not duck.lowered


def test_lowering_fades_down_over_the_attack_time_across_slices() -> None:
    duck = Duck(12.0)
    duck.lower()
    assert duck.lowered
    slices = [_samples(duck.apply(_pcm(10000, SLICE), RATE)) for _ in range(6)]
    fade = np.concatenate(slices).astype(int)
    low = 10000 * 10 ** (-12 / 20)
    # 0.15 s is 2400 samples at 16 kHz: five 30 ms slices, never a step, then held.
    assert fade[0] == pytest.approx(10000, abs=10)  # one step in
    assert slices[0][-1] > low + 1000  # one slice is far from all the way down
    assert np.all(np.diff(fade) <= 0)
    assert np.max(np.abs(np.diff(fade))) < 10
    assert fade[2399] == pytest.approx(low, abs=2)
    assert np.all(slices[5] == slices[5][0])


def test_restoring_fades_back_up_more_slowly_then_passes_audio_untouched() -> None:
    duck = Duck(20.0)
    duck.lower()
    _settled(duck)
    duck.restore()
    assert not duck.lowered
    fade = np.concatenate(
        [_samples(duck.apply(_pcm(8000, SLICE), RATE)) for _ in range(10)]
    ).astype(int)
    # 0.3 s is 4800 samples: ten slices from 20 dB down back to full.
    assert fade[0] == pytest.approx(800, abs=5)
    assert fade[2399] < 8000 * 10 ** (-9 / 20)  # halfway up in dB at the halfway point
    assert fade[-1] == 8000
    assert np.all(np.diff(fade) >= 0)
    pcm = _pcm(8000)
    assert duck.apply(pcm, RATE) is pcm


def test_a_fade_turned_around_partway_carries_on_from_where_it_was() -> None:
    duck = Duck(12.0)
    duck.lower()
    down = _samples(duck.apply(_pcm(10000, 2 * SLICE), RATE)).astype(int)
    duck.restore()  # an "mm-hmm" before the volume was all the way down
    up = _samples(duck.apply(_pcm(10000, SLICE), RATE)).astype(int)
    assert abs(up[0] - down[-1]) < 10  # no jump at the turn
    assert down[-1] > 10000 * 10 ** (-12 / 20)  # it never got all the way down
    assert np.all(np.diff(up) >= 0)


def test_lowering_from_another_thread_takes_effect_on_the_next_slice() -> None:
    duck = Duck(6.0)
    worker = threading.Thread(target=duck.lower)
    worker.start()
    worker.join()
    assert _samples(duck.apply(_pcm(1000), RATE))[-1] < 1000


def test_the_sink_plays_and_taps_the_ducked_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    tapped: list[bytes] = []
    aec = EchoCanceller()
    monkeypatch.setattr(aec, "tap_playback", lambda pcm, _rate: tapped.append(pcm))
    duck = Duck(12.0)
    duck.lower()
    _settled(duck)  # finish the fade, so the next slice is held low
    stream = FakeOutputStream()
    sink = open_sounddevice_sink(monkeypatch, stream, aec=aec, duck=duck)
    sink.write(_pcm(10000))
    played = b"".join(stream.written)
    assert _samples(played).max() == pytest.approx(2512, abs=2)
    # The echo canceller is told what the speaker really played.
    assert b"".join(tapped) == played


def test_the_sink_fades_at_its_own_sample_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    duck = Duck(12.0)
    duck.lower()  # not settled: the fade happens inside the sink's writes
    stream = FakeOutputStream()
    sink = open_sounddevice_sink(monkeypatch, stream, duck=duck)
    rate = sink.sample_rate
    sink.write(_pcm(10000, int(rate * 0.3)))
    played = _samples(b"".join(stream.written)).astype(int)
    low = 10000 * 10 ** (-12 / 20)
    reached = int(np.argmax(played <= low + 1))
    # All the way down 0.15 s in, at the sink's rate; a wrong rate would land far off.
    assert reached == pytest.approx(rate * 0.15, abs=rate * 0.005)


def test_the_duck_depth_is_read_and_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    assert BargeTune().duck_db == 0.0  # off unless asked for
    monkeypatch.setenv("FISH_VOICE_BARGE_DUCK_DB", "12")
    assert BargeTune.from_env().duck_db == 12.0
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
