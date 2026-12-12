"""Room tone: the bed itself, the session's speaker line it plays on, and when a session opens one."""

from __future__ import annotations

import threading
import time
import wave
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from session_fakes import make_ctx

from fish_audio_suite_voice.capture.aec import EchoCanceller
from fish_audio_suite_voice.config.tune import AecTune
from fish_audio_suite_voice.session import duplex
from fish_audio_suite_voice.tts import room_tone
from fish_audio_suite_voice.tts.playback import SounddeviceSink
from fish_audio_suite_voice.tts.reply_mark import ReplyMark
from fish_audio_suite_voice.tts.room_tone import RoomTone, level_rms, mix, record_room_tone
from fish_audio_suite_voice.tts.speaker_line import CallbackTiming, SpeakerLine
from fish_audio_suite_voice.tts.tune import RoomToneTune

RATE = 44100


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2)))


def _pcm(samples: bytes) -> np.ndarray:
    return np.frombuffer(samples, dtype=np.int16).astype(np.float64)


def _run(tone: RoomTone, seconds: float, *, reply_playing: bool = False) -> np.ndarray:
    step = RATE // 100
    parts = [tone.next(step, reply_playing=reply_playing) for _ in range(round(seconds * 100))]
    return np.concatenate(parts)


def _faded_in(tune: RoomToneTune | None = None) -> RoomTone:
    tone = RoomTone(tune or RoomToneTune(enabled=True), RATE)
    tone.fade_in()
    _run(tone, 0.5)  # past the fade-in
    return tone


def test_the_bed_sits_at_its_level_and_never_drops_to_silence() -> None:
    tone = _faded_in()
    bed = _run(tone, 2.0)
    assert _rms(bed) == pytest.approx(level_rms(-66.0), rel=0.15)
    quiet = np.abs(np.rint(bed)) < 1
    longest = max(
        (len(run) for run in "".join("1" if q else "0" for q in quiet).split("0")), default=0
    )
    assert longest < RATE // 1000  # no silent run as long as a millisecond


def test_the_bed_is_wideband_room_air_without_rumble() -> None:
    bed = _run(_faded_in(), 2.0)
    power = np.abs(np.fft.rfft(bed)) ** 2
    freqs = np.fft.rfftfreq(bed.size, 1 / RATE)
    total = power.sum()
    assert power[freqs < 60].sum() / total < 0.01  # nothing under the band
    assert power[freqs > 4000].sum() / total > 0.01  # not telephone-narrow


def test_the_generated_loop_repeats_without_a_step() -> None:
    tone = _faded_in()
    loop = round(RATE * 8.0)
    bed = _run(tone, 17.0)  # runs through the loop point twice
    steps = np.abs(np.diff(bed))
    at = np.arange(loop - 5, loop + 5) - round(RATE * 0.5)
    at = at[(at > 0) & (at < steps.size)]
    assert steps[at].max() < 6 * np.percentile(steps, 99)


def test_fading_out_reaches_silence_and_stays_there() -> None:
    tone = _faded_in()
    tone.fade_out()
    _run(tone, 0.5)
    assert tone.silent
    assert not np.any(_run(tone, 0.1))


def test_the_lift_raises_the_bed_only_while_a_reply_plays() -> None:
    tone = _faded_in(RoomToneTune(enabled=True, lift_db=6.0))
    steady = _rms(_run(tone, 1.0))
    lifted = _run(tone, 1.0, reply_playing=True)
    assert _rms(lifted[RATE // 2 :]) == pytest.approx(steady * 10 ** (6 / 20), rel=0.15)
    assert np.abs(np.diff(lifted)).max() < 6 * np.percentile(np.abs(np.diff(lifted)), 99.9)
    back = _run(tone, 1.0)
    assert _rms(back[RATE // 2 :]) == pytest.approx(steady, rel=0.15)


def test_the_lift_takes_its_whole_ramp() -> None:
    tone = _faded_in(RoomToneTune(enabled=True, lift_db=6.0))
    step = RATE // 100
    steady = _rms(tone.next(step))
    halfway = [tone.next(step, reply_playing=True) for _ in range(5)]  # 50 ms of a 100 ms ramp
    assert _rms(halfway[-1]) / steady < 10 ** (6 / 20) * 0.9  # not at the full lift yet


def test_the_dip_lowers_the_bed_only_after_a_long_silence() -> None:
    tone = _faded_in(RoomToneTune(enabled=True, dip_db=6.0, dip_after_s=2.0))
    early = _rms(_run(tone, 1.0))
    later = _run(tone, 4.0)
    assert _rms(later[-RATE:]) == pytest.approx(early / 10 ** (6 / 20), rel=0.2)


def test_mixing_adds_the_bed_under_the_reply_and_clips_at_full_scale() -> None:
    reply = np.array([1000, 32000, -32000], dtype=np.int16).tobytes()
    mixed = _pcm(mix(reply, np.array([10.0, 2000.0, -2000.0])))
    assert list(mixed) == [1010, 32767, -32768]
    assert list(_pcm(mix(b"", np.array([3.4, -3.6])))) == [3, -4]


def _wav(path: Path, samples: np.ndarray, rate: int = 22050) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.astype(np.int16).tobytes())
    return path


def test_a_recording_loops_at_the_set_level(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    path = _wav(tmp_path / "room.wav", rng.normal(0, 3000, 22050))
    tone = _faded_in(RoomToneTune(enabled=True, file=str(path), level_db=-45.0))
    assert _rms(_run(tone, 3.0)) == pytest.approx(level_rms(-45.0), rel=0.15)


def _band_power(samples: np.ndarray, lo: float, hi: float) -> float:
    power = np.abs(np.fft.rfft(samples)) ** 2
    freqs = np.fft.rfftfreq(samples.size, 1 / RATE)
    return float(power[(freqs >= lo) & (freqs < hi)].sum())


def test_a_recording_loses_its_rumble_and_hum_before_its_level_is_set(tmp_path: Path) -> None:
    # Like a real desk recording: a loud 38 Hz fan, 120 Hz mains hum, and a quiet room.
    seconds = np.arange(RATE * 4) / RATE
    rng = np.random.default_rng(3)
    room = np.convolve(rng.normal(0, 60, seconds.size), np.ones(4) / 4, mode="same")
    take = 3000 * np.sin(2 * np.pi * 37.7 * seconds) + 300 * np.sin(2 * np.pi * 120 * seconds)
    path = _wav(tmp_path / "desk.wav", take + room, rate=RATE)
    tone = _faded_in(RoomToneTune(enabled=True, file=str(path), level_db=-66.0))
    bed = _run(tone, 3.0)
    assert _rms(bed) == pytest.approx(level_rms(-66.0), rel=0.15)  # set by the room, not the fan
    total = _band_power(bed, 0, RATE / 2)
    assert _band_power(bed, 0, 75) / total < 1e-3  # the rumble is gone
    # And the hum: its band holds no more than the room around it does.
    assert _band_power(bed, 118, 122) / 4 < 2 * _band_power(bed, 100, 116) / 16


def test_the_generated_bed_follows_a_measured_quiet_room() -> None:
    bed = _run(_faded_in(), 8.0)
    power = np.abs(np.fft.rfft(bed)) ** 2
    freqs = np.fft.rfftfreq(bed.size, 1 / RATE)

    def octave(centre: float) -> float:
        band = (freqs >= centre / np.sqrt(2)) & (freqs < centre * np.sqrt(2))
        return 10 * np.log10(power[band].mean())

    # Measured in a real room: about -2.5 dB an octave low down, steeper above 1 kHz,
    # then a flat hiss floor at the top.
    assert -4.0 < octave(500) - octave(250) < -1.5
    assert octave(4000) - octave(2000) < -6.0
    assert octave(16000) - octave(8000) > -4.0


def test_a_recording_with_a_stretch_of_digital_silence_is_refused(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    take = rng.normal(0, 200, RATE * 3)
    take[RATE : RATE * 2] = 0  # a second of dropout in the middle
    path = _wav(tmp_path / "gap.wav", take, rate=RATE)
    with pytest.raises(ValueError, match="digital silence"):
        RoomTone(RoomToneTune(enabled=True, file=str(path)), RATE)


def test_a_recording_too_short_to_loop_is_refused(tmp_path: Path) -> None:
    path = _wav(tmp_path / "blip.wav", np.ones(100) * 1000)
    with pytest.raises(ValueError, match="too short"):
        RoomTone(RoomToneTune(enabled=True, file=str(path)), RATE)


def test_room_tone_settings_are_read_and_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    for suffix in ("", "_DB", "_LIFT_DB", "_DIP_DB", "_DIP_AFTER", "_FILE"):
        monkeypatch.delenv(f"FISH_VOICE_ROOM_TONE{suffix}", raising=False)
    assert RoomToneTune.from_env() == RoomToneTune()  # off, -66 dBFS, steady
    monkeypatch.setenv("FISH_VOICE_ROOM_TONE", "1")
    monkeypatch.setenv("FISH_VOICE_ROOM_TONE_DB", "-60")
    tune = RoomToneTune.from_env()
    assert tune.enabled
    assert tune.level_db == -60.0
    with pytest.raises(ValueError, match="level_db"):
        RoomToneTune(level_db=-20.0)
    with pytest.raises(ValueError, match="lift_db"):
        RoomToneTune(lift_db=9.0)


class _Tapped(EchoCanceller):
    def __init__(self) -> None:
        super().__init__(AecTune(enabled=False))
        self.heard: list[bytes] = []

    def tap_playback(self, pcm: bytes, sample_rate: int) -> None:
        del sample_rate
        self.heard.append(pcm)


class _Status:
    def __init__(self, *, underflow: bool = False) -> None:
        self.output_underflow = underflow


class _CallbackStream:
    """A PortAudio callback stream that the test drives one block at a time."""

    def __init__(self, callback: Callable[..., None]) -> None:
        self.callback = callback
        self.played: list[bytes] = []
        self.stopped = False
        self.closed = False

    def pull(self, frames: int = 441, *, underflow: bool = False) -> bytes:
        block = bytearray(frames * 2)
        self.callback(block, frames, None, _Status(underflow=underflow))
        self.played.append(bytes(block))
        return bytes(block)

    def pull_s(self, seconds: float) -> bytes:
        return b"".join(self.pull() for _ in range(round(seconds * 100)))

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def _line(aec: EchoCanceller | None = None) -> tuple[SpeakerLine, list[_CallbackStream]]:
    opened: list[_CallbackStream] = []

    def open_stream(callback: Callable[..., None]) -> _CallbackStream:
        opened.append(_CallbackStream(callback))
        return opened[-1]

    line = SpeakerLine(open_stream, RoomTone(RoomToneTune(enabled=True), RATE), aec=aec)
    line.open()
    return line, opened


def test_the_line_plays_the_bed_before_any_reply_and_taps_all_of_it() -> None:
    aec = _Tapped()
    line, (stream,) = _line(aec)
    stream.pull_s(0.5)  # past the fade-in
    bed = _pcm(stream.pull_s(0.5))
    assert _rms(bed) == pytest.approx(level_rms(-66.0), rel=0.2)
    assert b"".join(aec.heard) == b"".join(stream.played)  # the AEC hears the bed too
    line.close()
    assert stream.stopped
    assert stream.closed


def test_a_reply_is_mixed_over_the_bed_as_it_plays_and_counted_alone() -> None:
    line, (stream,) = _line()
    stream.pull_s(0.5)
    mark = ReplyMark()
    sink = SounddeviceSink(line=line, reply_mark=mark)
    sink.start()
    reply = (np.ones(4410) * 5000).astype(np.int16).tobytes()  # 0.1 s of a flat tone
    sink.write(reply)
    assert not mark.playing()  # queued, not yet heard
    played = _pcm(stream.pull_s(0.1))
    assert mark.playing()  # marked as the callback played it
    assert sink.bytes_played() == len(reply)  # the bed is not counted as the reply
    assert np.any(played != 5000)  # the bed sits under it
    assert abs(np.median(played) - 5000) < 50
    after = _pcm(stream.pull_s(0.1))
    assert abs(np.median(after)) < 50  # back to the bed alone
    sink.finish()


def test_a_finished_reply_waits_until_its_queue_has_played() -> None:
    line, (stream,) = _line()
    line.begin_reply()
    line.write_reply(b"\x00\x10" * 4410)
    pulls = threading.Timer(0.05, lambda: stream.pull_s(0.2))
    pulls.start()
    started = time.monotonic()
    line.end_reply()
    pulls.join()
    assert time.monotonic() - started >= 0.04  # it waited for the callback to take it
    line.close()


def test_a_cut_empties_the_queue_at_once_and_the_bed_plays_on() -> None:
    line, (stream,) = _line()
    stream.pull_s(0.5)
    line.begin_reply()
    line.write_reply((np.ones(4410) * 5000).astype(np.int16).tobytes())
    started = time.perf_counter()  # monotonic() ticks every ~16 ms on Windows
    line.end_reply(kill=True)
    # Nothing pulls the queue here, so a cut that waited for it would block, not run late.
    assert time.perf_counter() - started < 0.05
    after = _pcm(stream.pull_s(0.1))
    assert abs(np.median(after)) < 50  # none of the cut reply is heard


def test_a_cut_fades_the_voice_out_instead_of_stopping_mid_waveform() -> None:
    line, (stream,) = _line()
    stream.pull_s(0.5)
    line.begin_reply()
    line.write_reply((np.ones(4410) * 8000).astype(np.int16).tobytes())
    stream.pull(220)  # the reply is playing when the cut comes
    line.end_reply(kill=True)
    after = _pcm(b"".join(stream.pull(441) for _ in range(4)))
    fade = after[: round(RATE * 0.02)]
    assert fade[0] > 7000  # it carries on from where it was
    assert np.all(np.diff(fade) < 300)  # and only ever falls, never steps
    assert abs(fade[-1]) < 200
    assert abs(np.median(after[round(RATE * 0.025) :])) < 50  # then the bed alone


def test_a_write_waiting_on_a_full_queue_gives_up_at_a_cut() -> None:
    line, _streams = _line()
    line.begin_reply()
    slice_ = b"\x00\x10" * 441
    while line.write_reply(slice_)[0] and line._queued < RATE * 0.12 * 2:  # pyright: ignore[reportPrivateUsage]
        pass  # fill the queue to its limit
    waiting = threading.Thread(target=line.write_reply, args=(slice_,))
    waiting.start()
    time.sleep(0.02)
    line.end_reply(kill=True)
    waiting.join(timeout=1)
    assert not waiting.is_alive()
    # The waiting slice was abandoned: only the cut's short fade is left in the queue.
    assert line._queued <= round(RATE * 0.02) * 2  # pyright: ignore[reportPrivateUsage]


def test_a_slice_dropped_by_a_cut_is_not_counted_as_played() -> None:
    line, _streams = _line()
    sink = SounddeviceSink(line=line)
    sink.start()
    line.end_reply(kill=True)  # a cut lands while the reply thread is about to write
    original = line.write_reply
    line.write_reply = lambda pcm: (False, False)  # type: ignore[method-assign]
    sink.write(b"\x00\x10" * 441)
    line.write_reply = original  # type: ignore[method-assign]
    assert sink.bytes_played() == 0


def test_only_audio_the_line_has_played_counts_as_heard() -> None:
    line, (stream,) = _line()
    sink = SounddeviceSink(line=line)
    sink.start()
    sink.write(b"\x00\x10" * 4410)  # 0.1 s queued, none played yet
    assert sink.bytes_played() == 0
    stream.pull_s(0.05)
    assert sink.bytes_played() == 4410  # half of it has reached the device
    sink.finish(kill=True)
    assert sink.output_latency_s == line.output_latency_s


def test_a_write_after_the_reply_ended_is_dropped() -> None:
    line, _streams = _line()
    line.begin_reply()
    line.end_reply(kill=True)
    assert line.write_reply(b"\x00\x10" * 441) == (False, False)


def test_a_ducked_reply_leaves_the_bed_at_its_level() -> None:
    from fish_audio_suite_voice.tts.duck import Duck

    line, (stream,) = _line()
    stream.pull_s(0.5)
    bed = _rms(_pcm(stream.pull_s(0.2)))
    duck = Duck(12.0)
    duck.lower()
    duck.apply(np.zeros(44100, dtype=np.int16).tobytes(), 44100)  # finish the fade
    sink = SounddeviceSink(line=line, duck=duck)
    sink.start()
    sink.write((np.ones(4410) * 8000).astype(np.int16).tobytes())
    ducked = _pcm(stream.pull_s(0.1))
    # The reply is about 12 dB down (8000 to about 2000); what is left over it is the bed.
    assert abs(np.median(ducked[2205:]) - 8000 * 10 ** (-12 / 20)) < 150
    assert _rms(ducked[2205:] - np.median(ducked[2205:])) == pytest.approx(bed, rel=0.35)
    sink.finish(kill=True)


def test_an_underflow_is_reported_by_the_next_write() -> None:
    line, (stream,) = _line()
    line.begin_reply()
    stream.pull(underflow=True)
    assert line.write_reply(b"\x00\x10" * 441) == (True, True)
    assert line.write_reply(b"\x00\x10" * 441) == (True, False)


@pytest.fixture
def caplog_lines(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Turn debug on and collect the log lines."""
    monkeypatch.setenv("FISH_VOICE_DEBUG", "1")
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="DEBUG")
    try:
        yield lines
    finally:
        logger.remove(sink)


def test_an_underflow_with_only_the_bed_playing_is_not_blamed_on_the_next_reply(
    caplog_lines: list[str],
) -> None:
    line, (stream,) = _line()
    stream.pull(underflow=True)  # no reply yet: only room tone ran dry
    line.begin_reply()
    assert line.write_reply(b"\x00\x10" * 441) == (True, False)
    assert any(text.startswith("tts.line 1 underflow(s)") for text in caplog_lines)


def test_the_callback_timing_shows_a_late_callback() -> None:
    timing = CallbackTiming()

    class _When:
        currentTime = 10.0  # noqa: N815 - PortAudio's field names
        outputBufferDacTime = 10.012  # noqa: N815

    timing.note(441, RATE, _When())
    time.sleep(0.04)  # a callback that should come every 10 ms comes 40 ms late
    timing.note(441, RATE, _When())
    text = timing.take()
    assert text.startswith("period=10.0ms max_gap=")
    gap = int(text.split("max_gap=")[1].split("ms")[0])
    assert gap >= 35
    assert text.endswith("min_headroom=12ms")
    assert timing.take().endswith("min_headroom=-")  # taken: the next window starts empty


def test_closing_fades_the_bed_out_before_stopping() -> None:
    line, (stream,) = _line()
    stream.pull_s(0.5)
    closed = threading.Event()

    def keep_pulling() -> None:
        # The device keeps asking for blocks until the stream is stopped.
        while not closed.is_set():
            stream.pull()
            time.sleep(0.002)

    pulls = threading.Thread(target=keep_pulling)
    pulls.start()
    line.close()
    closed.set()
    pulls.join()
    assert line.tone.silent
    assert stream.stopped


def test_a_stalled_reply_does_not_lift_the_bed() -> None:
    line, (stream,) = _line()
    line.tone.tune = RoomToneTune(enabled=True, lift_db=6.0)
    stream.pull_s(0.5)
    steady = _rms(_pcm(stream.pull_s(0.3)))
    line.begin_reply()  # the reply has started, but none of its audio has arrived
    stalled = _rms(_pcm(stream.pull_s(0.3)))
    assert stalled == pytest.approx(steady, rel=0.25)


def test_a_cut_reply_keeps_the_lift_while_its_faded_tail_plays() -> None:
    line, (stream,) = _line()
    line.tone.tune = RoomToneTune(enabled=True, lift_db=6.0)
    stream.pull_s(0.5)
    line.begin_reply()
    line.write_reply(b"\x00\x00" * 4410)  # silent reply audio, so only the bed is measured
    stream.pull_s(0.05)  # the lift has ramped part of the way
    level = line.tone._level  # pyright: ignore[reportPrivateUsage]
    line.end_reply(kill=True)
    stream.pull(441)  # half of the 20 ms faded tail
    assert line.tone._level >= level  # pyright: ignore[reportPrivateUsage]  # still lifting


def test_the_bed_alone_never_marks_the_reply_as_playing() -> None:
    line, (stream,) = _line()
    mark = ReplyMark()
    line.begin_reply(mark)
    stream.pull_s(0.3)  # the bed plays the whole time, with no reply queued
    assert not mark.playing()


def test_a_recording_of_the_room_is_written_as_a_loopable_wav(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rng = np.random.default_rng(2)

    class Sd:
        @staticmethod
        def rec(frames: int, **_kwargs: object) -> np.ndarray:
            return (rng.normal(0, 30, (frames, 1))).astype(np.int16)

        @staticmethod
        def wait() -> None:
            return None

    monkeypatch.setattr(room_tone, "load_sounddevice", lambda: Sd)
    path = tmp_path / "room.wav"
    level = record_room_tone(path, seconds=2.0, sample_rate=RATE)
    assert -62 < level < -58  # an RMS of 30 is about -61 dBFS
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, RATE)
    tone = _faded_in(RoomToneTune(enabled=True, file=str(path)))
    assert _rms(_run(tone, 1.0)) == pytest.approx(level_rms(-66.0), rel=0.2)


def test_a_room_tone_file_that_cannot_be_read_ends_the_session_cleanly(tmp_path: Path) -> None:
    ctx = make_ctx()
    bad = replace(
        ctx.config,
        playback="sounddevice",
        room_tone=RoomToneTune(enabled=True, file=str(tmp_path / "missing.wav")),
    )
    with pytest.raises(FileNotFoundError):
        duplex._room_tone_line(replace(ctx, config=bad))  # pyright: ignore[reportPrivateUsage]


def test_a_session_opens_a_line_only_for_room_tone_on_the_speaker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ctx = make_ctx()
    assert duplex._room_tone_line(ctx) is None  # pyright: ignore[reportPrivateUsage]  # off by default
    on = replace(ctx.config, room_tone=RoomToneTune(enabled=True))
    assert duplex._room_tone_line(replace(ctx, config=on)) is None  # pyright: ignore[reportPrivateUsage]  # stdout sink
    speaker = replace(on, playback="sounddevice")
    line = duplex._room_tone_line(replace(ctx, config=speaker))  # pyright: ignore[reportPrivateUsage]
    assert isinstance(line, SpeakerLine)
    assert "room tone" not in capsys.readouterr().err
    loud = replace(
        speaker,
        room_tone=RoomToneTune(enabled=True, level_db=-35.0),
        aec=AecTune(enabled=False),
    )
    duplex._room_tone_line(replace(ctx, config=loud))  # pyright: ignore[reportPrivateUsage]
    assert "room tone at -35 dBFS can reach the mic" in capsys.readouterr().err
