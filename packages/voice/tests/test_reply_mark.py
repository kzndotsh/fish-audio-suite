"""``ReplyMark``: whether the reply's own voice is playing, as the speaker sink marks it."""

from __future__ import annotations

import pytest
from wire_helpers import FakeOutputStream, open_sounddevice_sink

from fish_audio_suite_voice.tts import reply_mark
from fish_audio_suite_voice.tts.reply_mark import ReplyMark


def test_a_slice_keeps_the_reply_playing_for_its_length_and_the_window() -> None:
    mark = ReplyMark()
    assert not mark.playing()
    mark.note(1.0)
    assert mark.playing(0.0)
    mark.clear()
    assert not mark.playing()


def test_the_reply_stops_counting_once_its_audio_and_the_window_run_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr(reply_mark.time, "monotonic", lambda: now[0])
    mark = ReplyMark()
    mark.note(0.5)
    now[0] = 100.8  # 0.5 s of audio plus the 0.4 s window has not run out
    assert mark.playing()
    now[0] = 101.0
    assert not mark.playing()
    mark.note(-1.0)  # a negative length counts as an empty slice played now
    assert not mark.playing(0.0)


def test_the_speaker_sink_marks_each_reply_slice_it_plays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mark = ReplyMark()
    stream = FakeOutputStream()
    sink = open_sounddevice_sink(monkeypatch, stream, reply_mark=mark)
    assert not mark.playing()
    sink.write(b"\x00\x10" * 4410)  # 0.1 s at 44.1 kHz
    assert stream.written
    assert mark.playing()  # the default window, so a slow test machine cannot expire it


def test_a_fresh_mark_is_not_playing_even_right_after_the_clock_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reply_mark.time, "monotonic", lambda: 0.1)
    assert not ReplyMark().playing()


def test_the_sink_marks_a_slice_as_playing_until_it_leaves_the_device_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [50.0]
    monkeypatch.setattr(reply_mark.time, "monotonic", lambda: now[0])
    mark = ReplyMark()
    stream = FakeOutputStream(latency=0.2)
    sink = open_sounddevice_sink(monkeypatch, stream, reply_mark=mark)
    sink.write(b"\x00\x10" * 441)  # one 10 ms slice at 44.1 kHz
    now[0] = 50.15  # past the slice itself, but it is still in the 0.2 s buffer
    assert mark.playing(0.0)
    now[0] = 50.25
    assert not mark.playing(0.0)
