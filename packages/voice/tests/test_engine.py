"""The headless engine: listen, speak, barge-in carry-over and stop, with fakes at every edge."""

from __future__ import annotations

import io
import threading
import time
import wave
from collections.abc import Iterator
from typing import Any, Literal

import pytest
from session_fakes import make_config
from voice_fakes import FakeGate, ScriptedMic, make_result

from fish_audio_suite_kit import FishAuthError, FishHttpError
from fish_audio_suite_voice import (
    CallHandle,
    RecognitionError,
    SpeakResult,
    Utterance,
    VoiceEngine,
)
from fish_audio_suite_voice import engine as engine_module
from fish_audio_suite_voice.asr.result import BargeIn, NoTurn, Transcript
from fish_audio_suite_voice.session.events import (
    EVENTS,
    Dropped,
    Event,
    Heard,
    Listening,
    Speaking,
)
from fish_audio_suite_voice.session.state import session_speaker
from fish_audio_suite_voice.tts.speaker import FishSpeaker
from fish_audio_suite_voice.tts.websocket import TtsResult


def _wav(seconds: float = 1.0) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16_000)
        out.writeframes(b"\0\0" * int(16_000 * seconds))
    return buffer.getvalue()


class Recorder:
    """Stands in for ``record_utterance``: returns a clip and notes how it was asked."""

    def __init__(self, clip: bytes | None = None) -> None:
        self.clip = clip
        self.calls: list[dict[str, Any]] = []

    def __call__(self, mic: object, stop: threading.Event, **kwargs: Any) -> bytes | None:
        del mic
        self.calls.append({"stop": stop, **kwargs})
        return self.clip


def _engine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    clip: bytes | None = None,
    heard: Transcript | NoTurn | None = None,
    gate: FakeGate | None = None,
) -> tuple[VoiceEngine, Recorder, FishSpeaker]:
    recorder = Recorder(clip)
    monkeypatch.setattr(engine_module, "record_utterance", recorder)
    monkeypatch.setattr(engine_module, "BargeGate", lambda **_kw: gate or FakeGate())
    config = make_config()
    speaker = session_speaker(config)
    engine = VoiceEngine(
        config,
        mic=ScriptedMic(),
        speaker=speaker,
        transcriber=lambda _wav, _cancel: heard or NoTurn("noise"),
    )
    return engine, recorder, speaker


def _events() -> tuple[list[Event], Any]:
    seen: list[Event] = []
    return seen, EVENTS.subscribe(seen.append)


def _speak_with(
    monkeypatch: pytest.MonkeyPatch, speaker: FishSpeaker, result: TtsResult, log: list[Any]
) -> None:
    def speak(text: Any, sink: Any, **kwargs: Any) -> TtsResult:
        del sink
        log.append(text if isinstance(text, str) else "".join(text))
        log.append(kwargs["cancel"])
        return result

    monkeypatch.setattr(speaker, "speak_shaped", speak)
    monkeypatch.setattr(speaker, "speak_stream", speak)


def test_listen_returns_the_utterance_with_its_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, recorder, _ = _engine(
        monkeypatch, clip=_wav(1.5), heard=Transcript("hello there", asr_ms=120.0)
    )
    seen, off = _events()
    with engine:
        said = engine.listen()
    off()
    assert said == Utterance("hello there", duration_s=1.5, asr_ms=120.0)
    assert recorder.calls[0]["give_up_frames"] is None
    assert [type(e) for e in seen] == [Listening, Heard]
    assert engine.state == "idle"


def test_listen_timeout_becomes_frames_and_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, recorder, _ = _engine(monkeypatch, clip=None)
    assert engine.listen(timeout_s=1.0) is None
    assert recorder.calls[0]["give_up_frames"] == 34  # ceil(1000 / 30)
    with pytest.raises(ValueError, match="timeout_s"):
        engine.listen(timeout_s=-1)


@pytest.mark.parametrize("words", ["thanks for watching", "um"])
def test_listen_drops_junk_and_says_why(monkeypatch: pytest.MonkeyPatch, words: str) -> None:
    engine, _, _ = _engine(monkeypatch, clip=_wav(), heard=Transcript(words))
    seen, off = _events()
    assert engine.listen() is None
    off()
    assert any(isinstance(e, Dropped) for e in seen)


@pytest.mark.parametrize(("reason", "fatal"), [("again", False), ("fatal", True)])
def test_listen_raises_when_recognition_fails(
    monkeypatch: pytest.MonkeyPatch, reason: Literal["again", "fatal"], fatal: bool
) -> None:
    engine, _, _ = _engine(monkeypatch, clip=_wav(), heard=NoTurn(reason))
    with pytest.raises(RecognitionError) as caught:
        engine.listen()
    assert caught.value.fatal is fatal
    assert engine.state == "idle"


def test_speak_whole_text_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, speaker = _engine(monkeypatch)
    log: list[Any] = []
    _speak_with(
        monkeypatch, speaker, make_result("Hello world.", bytes_played=9, got_audio=True), log
    )
    result = engine.speak("Hello world.")
    assert result == SpeakResult(completed=True, heard="Hello world.")
    assert log[0] == "Hello world."
    assert engine.state == "idle"


def test_speak_skips_junk(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, speaker = _engine(monkeypatch)
    log: list[Any] = []
    _speak_with(monkeypatch, speaker, make_result(), log)
    assert engine.speak("...") == SpeakResult(completed=True, heard="")
    assert log == []


def test_speak_reports_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, speaker = _engine(monkeypatch)
    _speak_with(monkeypatch, speaker, make_result(error_message="socket dropped"), [])
    result = engine.speak("Hi there")
    assert not result.completed
    assert result.error == "socket dropped"


def test_speak_joins_a_stream_of_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, speaker = _engine(monkeypatch)
    log: list[Any] = []

    def speak_stream(deltas: Any, sink: Any, **kwargs: Any) -> TtsResult:
        del sink
        log.append(deltas)
        log.append(kwargs["cancel"])
        return make_result("One two three.", bytes_played=1, got_audio=True)

    monkeypatch.setattr(speaker, "speak_stream", speak_stream)

    def chunks() -> Iterator[str]:
        yield from ("One ", "two ", "three.")

    pieces = chunks()
    result = engine.speak(pieces)
    assert log[0] is pieces  # the speaker reads it off the TTS loop itself
    assert result.completed
    assert result.heard == "One two three."


def test_a_barge_in_returns_what_was_heard_and_the_next_listen_starts_from_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = b"\x01\x00" * 480
    gate = FakeGate(clip, resume_at=77)
    engine, recorder, speaker = _engine(
        monkeypatch, clip=_wav(), heard=Transcript("wait, stop"), gate=gate
    )
    _speak_with(
        monkeypatch,
        speaker,
        make_result("[calm] First part of", bytes_played=5, got_audio=True, cancelled=True),
        [],
    )
    spoken = engine.speak("First part of a long reply.")
    assert not spoken.completed
    assert spoken.interrupted_by == "barge_in"
    assert spoken.heard == "First part of"
    assert isinstance(spoken.interruption, BargeIn)
    assert spoken.interruption.pcm == clip
    assert spoken.interruption.since == 77
    said = engine.listen(timeout_s=5)
    assert said is not None
    assert said.over_reply
    assert recorder.calls[0]["carried"] == spoken.interruption
    assert recorder.calls[0]["give_up_frames"] is None  # speech is already under way
    engine.listen()
    assert recorder.calls[1]["carried"] is None  # taken once


def test_a_later_speak_drops_the_barge_in_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = FakeGate(b"\x01\x00" * 480, resume_at=77)
    engine, recorder, speaker = _engine(monkeypatch, clip=_wav(), heard=Transcript("ok"), gate=gate)
    _speak_with(monkeypatch, speaker, make_result("Hi", bytes_played=1, cancelled=True), [])
    assert engine.speak("Hi there").interrupted_by == "barge_in"
    engine.speak("Sorry, go on.", barge_in=False)
    engine.listen()
    assert recorder.calls[0]["carried"] is None


def test_a_sink_that_fails_to_build_starts_no_barge_watch(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = FakeGate()
    engine, _, _ = _engine(monkeypatch, gate=gate)

    def broken(*_args: Any, **_kw: Any) -> Any:
        raise OSError("no output device")

    monkeypatch.setattr(engine_module, "make_sink", broken)
    with pytest.raises(OSError, match="no output device"):
        engine.speak("Hello there")
    assert gate.armed == 0
    assert engine.state == "idle"


def test_speak_without_barge_in_builds_no_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, speaker = _engine(monkeypatch)

    def no_gate(**_kw: Any) -> FakeGate:
        raise AssertionError("barge_in=False must not watch the mic")

    monkeypatch.setattr(engine_module, "BargeGate", no_gate)
    _speak_with(monkeypatch, speaker, make_result("Hi there", bytes_played=1, got_audio=True), [])
    assert engine.speak("Hi there", barge_in=False).completed


def test_stop_from_another_thread_ends_a_speak(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, speaker = _engine(monkeypatch)
    started = threading.Event()

    def speak(text: str, sink: Any, **kwargs: Any) -> TtsResult:
        del text, sink
        started.set()
        assert kwargs["cancel"].wait(timeout=5), "stop() never reached the turn"
        return make_result("Hel", bytes_played=1, got_audio=True, cancelled=True)

    monkeypatch.setattr(speaker, "speak_shaped", speak)
    results: list[SpeakResult] = []
    worker = threading.Thread(target=lambda: results.append(engine.speak("Hello there")))
    worker.start()
    assert started.wait(timeout=5)
    assert engine.state == "speaking"
    engine.stop()  # does not wait for the engine's lock
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert results[0].interrupted_by == "stop"
    assert results[0].heard == "Hel"
    assert engine.state == "idle"


def test_stop_from_another_thread_ends_a_listen(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _ = _engine(monkeypatch)
    waiting = threading.Event()

    def record(mic: object, stop: threading.Event, **_kw: Any) -> bytes | None:
        del mic
        waiting.set()
        stop.wait(timeout=5)
        return _wav()

    monkeypatch.setattr(engine_module, "record_utterance", record)
    results: list[Utterance | None] = []
    worker = threading.Thread(target=lambda: results.append(engine.listen()))
    worker.start()
    assert waiting.wait(timeout=5)
    assert engine.state == "listening"
    engine.stop()
    worker.join(timeout=5)
    assert results == [None]


def test_stop_also_ends_a_listen_still_waiting_for_the_engine_without_waiting_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, recorder, speaker = _engine(monkeypatch, clip=_wav(), heard=Transcript("hello"))
    stops: list[bool] = []

    def record(mic: object, stop: threading.Event, **kwargs: Any) -> bytes | None:
        stops.append(stop.is_set())
        recorder(mic, stop, **kwargs)
        return None if stop.is_set() else _wav()

    monkeypatch.setattr(engine_module, "record_utterance", record)
    started = threading.Event()

    def speak(text: str, sink: Any, **kwargs: Any) -> TtsResult:
        del text, sink
        started.set()
        assert kwargs["cancel"].wait(timeout=5), "stop() never reached the turn"
        return make_result(cancelled=True)

    monkeypatch.setattr(speaker, "speak_shaped", speak)
    spoke: list[SpeakResult] = []
    heard: list[Utterance | None] = []
    speaking = threading.Thread(target=lambda: spoke.append(engine.speak("Hello there")))
    speaking.start()
    assert started.wait(timeout=5)
    listening = threading.Thread(target=lambda: heard.append(engine.listen()))
    listening.start()
    for _ in range(500):  # until the listen is registered and waiting for the lock
        if len(engine._calls) == 2:  # pyright: ignore[reportPrivateUsage]
            break
        threading.Event().wait(0.01)
    engine.stop()
    speaking.join(timeout=5)
    listening.join(timeout=5)
    assert spoke[0].interrupted_by == "stop"
    assert heard == [None]
    assert stops == []  # the listen gave up its place and never touched the mic
    assert engine.listen() is not None  # a later call is not stopped


def test_voice_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _ = _engine(monkeypatch)
    assert engine.voice_id == "voice"
    engine.set_voice(" other ")
    assert engine.voice_id == "other"
    with pytest.raises(ValueError, match="voice_id"):
        engine.set_voice(" ")
    engine.close()
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.listen()
    with pytest.raises(RuntimeError, match="closed"):
        engine.speak("hi")


def test_the_fish_transcriber_runs_on_its_own_loop_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake(wav: bytes, config: object, **kwargs: Any) -> Transcript:
        del config, kwargs
        return Transcript(f"{len(wav)} bytes")

    monkeypatch.setattr(engine_module, "hear_clip", fake)
    fish = engine_module.FishTranscriber(make_config())
    assert fish(b"abc", threading.Event()) == Transcript("3 bytes")
    fish.close()
    fish.close()
    assert fish(b"ab", threading.Event()) == Transcript("2 bytes")  # reopens on demand
    fish.close()


def test_the_fish_transcriber_stops_waiting_once_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    async def slow(wav: bytes, config: object, **kwargs: Any) -> Transcript:
        del wav, config, kwargs
        while not release.is_set():
            await engine_module.asyncio.sleep(0.01)
        return Transcript("late")

    monkeypatch.setattr(engine_module, "hear_clip", slow)
    fish = engine_module.FishTranscriber(make_config())
    cancel = threading.Event()
    cancel.set()
    assert fish(b"abc", cancel) == NoTurn("stopped")
    release.set()
    fish.close()


@pytest.mark.parametrize(
    ("error", "fatal"),
    [
        (FishAuthError(401, "invalid api key"), True),
        (FishHttpError(503, "upstream down"), False),
        (OSError("network is unreachable"), False),
    ],
)
def test_the_fish_transcriber_raises_what_failed(
    monkeypatch: pytest.MonkeyPatch, error: Exception, fatal: bool
) -> None:
    async def failing(wav: bytes, config: object, **kwargs: Any) -> Transcript:
        del wav, config, kwargs
        raise error

    monkeypatch.setattr(engine_module, "hear_clip", failing)
    fish = engine_module.FishTranscriber(make_config())
    try:
        with pytest.raises(RecognitionError) as caught:
            fish(b"abc", threading.Event())
        assert caught.value.fatal is fatal
        assert caught.value.__cause__ is error
        stopped = threading.Event()
        stopped.set()
        assert fish(b"abc", stopped) == NoTurn("stopped")  # a stopped listen reports nothing
    finally:
        fish.close()


def test_listen_drops_a_transcript_that_returns_after_a_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = Recorder(_wav())
    monkeypatch.setattr(engine_module, "record_utterance", recorder)

    def transcribe(_wav: bytes, cancel: threading.Event) -> Transcript:
        cancel.set()  # the stop lands while Fish is still recognising
        return Transcript("too late")

    engine = VoiceEngine(
        make_config(),
        mic=ScriptedMic(),
        speaker=session_speaker(make_config()),
        transcriber=transcribe,
    )
    seen, off = _events()
    with engine:
        said = engine.listen()
    off()
    assert said is None
    assert Heard not in [type(e) for e in seen]


def test_listen_returns_none_when_recognition_fails_after_a_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_module, "record_utterance", Recorder(_wav()))

    def transcribe(_wav: bytes, cancel: threading.Event) -> Transcript:
        cancel.set()
        raise RecognitionError("speech recognition failed (again)", fatal=False)

    engine = VoiceEngine(
        make_config(),
        mic=ScriptedMic(),
        speaker=session_speaker(make_config()),
        transcriber=transcribe,
    )
    with engine:
        assert engine.listen() is None


def test_listen_still_raises_a_recognition_failure_without_a_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_module, "record_utterance", Recorder(_wav()))

    def transcribe(_wav: bytes, _cancel: threading.Event) -> Transcript:
        raise RecognitionError("speech recognition failed (again)", fatal=False)

    engine = VoiceEngine(
        make_config(),
        mic=ScriptedMic(),
        speaker=session_speaker(make_config()),
        transcriber=transcribe,
    )
    with engine, pytest.raises(RecognitionError):
        engine.listen()


class _RecordingSink:
    """A sink that notes what the engine does with it."""

    def __init__(self, *, audio_format: str = "pcm") -> None:
        self.audio_format = audio_format
        self.calls: list[tuple[str, Any]] = []

    def start(self) -> None:
        self.calls.append(("start", None))

    def write(self, chunk: bytes) -> None:
        self.calls.append(("write", chunk))

    def finish(self, *, kill: bool = False) -> None:
        self.calls.append(("finish", kill))

    def bytes_played(self) -> int:
        return 0


def _play_engine(
    monkeypatch: pytest.MonkeyPatch, sink: _RecordingSink
) -> tuple[VoiceEngine, list[dict[str, Any]]]:
    engine, _, _ = _engine(monkeypatch)
    made: list[dict[str, Any]] = []

    def build(name: str, **kwargs: Any) -> _RecordingSink:
        made.append({"name": name, **kwargs})
        return sink

    monkeypatch.setattr(engine_module, "make_sink", build)
    return engine, made


def test_play_writes_the_pcm_through_the_speaker_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _RecordingSink()
    engine, made = _play_engine(monkeypatch, sink)
    seen, off = _events()
    assert engine.play(b"\x01\x00" * 8, sample_rate=44_100) is True
    off()
    assert [type(e) for e in seen] == [Speaking]
    assert sink.calls == [("start", None), ("write", b"\x01\x00" * 8), ("finish", False)]
    assert made[0]["sample_rate"] == 44_100
    assert engine.state == "idle"


def test_auto_output_latency_takes_the_larger_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    # A daemon's other threads starve a small buffer, and the speech crackles.
    sink = _RecordingSink()
    engine, made = _play_engine(monkeypatch, sink)
    assert engine.play(b"\0\0", sample_rate=24_000) is True
    assert made[0]["latency"] == "high"


def test_play_reports_a_stop_and_kills_the_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _RecordingSink()
    engine, _ = _play_engine(monkeypatch, sink)
    write = sink.write

    def stopped_write(chunk: bytes) -> None:
        write(chunk)
        engine.stop()

    monkeypatch.setattr(sink, "write", stopped_write)
    assert engine.play(b"\0\0", sample_rate=24_000) is False
    assert sink.calls[-1] == ("finish", True)


def test_play_skips_a_sink_that_does_not_take_pcm(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _RecordingSink(audio_format="mp3")
    engine, _ = _play_engine(monkeypatch, sink)
    assert engine.play(b"\0\0", sample_rate=24_000) is False
    assert sink.calls == []


def test_play_gives_up_when_the_engine_stays_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _RecordingSink()
    engine, _ = _play_engine(monkeypatch, sink)
    engine._running = True  # pyright: ignore[reportPrivateUsage]
    try:
        assert engine.play(b"\0\0", sample_rate=24_000, wait_s=0.01) is False
    finally:
        engine._running = False  # pyright: ignore[reportPrivateUsage]
    assert sink.calls == []
    assert engine.play(b"\0\0", sample_rate=24_000) is True  # the failed wait left nothing locked


def test_play_refuses_a_closed_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _play_engine(monkeypatch, _RecordingSink())
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.play(b"\0\0", sample_rate=24_000)


def test_play_closes_the_sink_when_a_write_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _RecordingSink()
    engine, _ = _play_engine(monkeypatch, sink)

    def broken(_chunk: bytes) -> None:
        raise OSError("device gone")

    monkeypatch.setattr(sink, "write", broken)
    with pytest.raises(OSError, match="device gone"):
        engine.play(b"\0\0", sample_rate=24_000)
    assert sink.calls[-1] == ("finish", False)
    assert engine.state == "idle"


def _hold_speak(
    monkeypatch: pytest.MonkeyPatch, speaker: FishSpeaker, started: threading.Event
) -> None:
    def speak(text: str, sink: Any, **kwargs: Any) -> TtsResult:
        del sink
        started.set()
        assert kwargs["cancel"].wait(timeout=5), "stop never reached the speech"
        return make_result(text, bytes_played=1, got_audio=True, cancelled=True)

    monkeypatch.setattr(speaker, "speak_shaped", speak)


def _wait_registered(engine: VoiceEngine, count: int) -> None:
    for _ in range(500):
        if len(engine._calls) == count:  # pyright: ignore[reportPrivateUsage]
            return
        threading.Event().wait(0.01)
    raise AssertionError("the calls never registered")


def test_stop_with_a_handle_ends_only_that_call_and_leaves_the_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _, speaker = _engine(monkeypatch, clip=_wav(), heard=Transcript("hello"))
    started = threading.Event()
    _hold_speak(monkeypatch, speaker, started)
    mine, theirs = CallHandle(), CallHandle()
    spoke: list[SpeakResult] = []
    heard: list[Utterance | None] = []
    speaking = threading.Thread(target=lambda: spoke.append(engine.speak("Hi", call=mine)))
    speaking.start()
    assert started.wait(timeout=5)
    listening = threading.Thread(target=lambda: heard.append(engine.listen(call=theirs)))
    listening.start()
    _wait_registered(engine, 2)
    engine.stop(call=mine)
    speaking.join(timeout=5)
    listening.join(timeout=5)
    assert spoke[0].interrupted_by == "stop"
    assert heard[0] is not None  # the other caller's queued listen ran
    assert mine.stopped
    assert not theirs.stopped


def test_a_stopped_handle_ends_the_next_call_given_it(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, recorder, _ = _engine(monkeypatch, clip=_wav(), heard=Transcript("hello"))
    handle = CallHandle()
    engine.stop(call=handle)  # before any call used it
    assert engine.listen(call=handle) is None
    assert engine.speak("Hello", call=handle).interrupted_by == "stop"
    assert recorder.calls == []  # the stopped listen never touched the mic
    assert engine.listen() is not None  # a call without it is untouched


def test_play_takes_a_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _RecordingSink()
    engine, _ = _play_engine(monkeypatch, sink)
    handle = CallHandle()
    engine.stop(call=handle)
    assert engine.play(b"\0\0", sample_rate=24_000, call=handle) is False
    assert engine.play(b"\0\0", sample_rate=24_000, call=CallHandle()) is True


def _barge_in_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[VoiceEngine, list[Any]]:
    engine, recorder, speaker = _engine(
        monkeypatch,
        clip=_wav(),
        heard=Transcript("wait stop"),
        gate=FakeGate(b"\x01\x00" * 480, resume_at=77),
    )
    _speak_with(
        monkeypatch, speaker, make_result("Hi", bytes_played=1, got_audio=True, cancelled=True), []
    )
    return engine, recorder.calls


def test_then_listen_keeps_the_engine_for_the_listen_that_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, calls = _barge_in_engine(monkeypatch)
    handle = CallHandle()
    result = engine.speak("Hello there", call=handle, then_listen=True)
    assert result.interrupted_by == "barge_in"
    rival: list[SpeakResult] = []
    thread = threading.Thread(target=lambda: rival.append(engine.speak("Another session")))
    thread.start()
    threading.Event().wait(0.1)
    assert rival == []  # kept out while the hold is on
    said = engine.listen(call=handle)
    thread.join(timeout=5)
    assert said is not None
    assert said.over_reply  # it started from the words that cut the speech off
    assert calls[0]["carried"] is not None
    assert len(rival) == 1


def test_a_hold_ends_with_a_stop_of_its_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _barge_in_engine(monkeypatch)
    handle = CallHandle()
    engine.speak("Hello there", call=handle, then_listen=True)
    engine.stop(call=handle)
    assert engine.speak("Another session").interrupted_by == "barge_in"  # not blocked


def test_a_stop_of_the_held_handle_drops_its_barge_in_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, calls = _barge_in_engine(monkeypatch)
    handle = CallHandle()
    engine.speak("Hello there", call=handle, then_listen=True)
    engine.stop(call=handle)
    engine.listen(call=CallHandle())  # another session's listen
    assert calls[0]["carried"] is None


def test_a_hold_that_runs_out_drops_its_barge_in_words(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, calls = _barge_in_engine(monkeypatch)
    monkeypatch.setattr(engine_module, "_HOLD_S", 0.0)
    engine.speak("Hello there", call=CallHandle(), then_listen=True)
    engine.listen(call=CallHandle())
    assert calls[0]["carried"] is None


def test_a_stop_of_everything_releases_the_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _barge_in_engine(monkeypatch)
    handle = CallHandle()
    engine.speak("Hello there", call=handle, then_listen=True)
    engine.stop()
    assert handle.stopped
    assert engine.speak("Another session").interrupted_by == "barge_in"  # not blocked


def test_a_stop_as_the_speech_ends_leaves_no_hold_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    # The stop lands while the barge-in result is being put together, after the engine looked
    # at whether the call was stopped: the engine must not stay kept for a stopped handle.
    engine, _ = _barge_in_engine(monkeypatch)
    handle = CallHandle()
    real = engine_module.strip_cue_tags

    def strip_and_stop(text: str) -> str:
        engine.stop(call=handle)
        return real(text)

    monkeypatch.setattr(engine_module, "strip_cue_tags", strip_and_stop)
    engine.speak("Hello there", call=handle, then_listen=True)
    monkeypatch.setattr(engine_module, "strip_cue_tags", real)
    assert handle.stopped
    assert engine._hold is None  # pyright: ignore[reportPrivateUsage]


def test_a_hold_runs_out(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _barge_in_engine(monkeypatch)
    monkeypatch.setattr(engine_module, "_HOLD_S", 0.2)
    engine.speak("Hello there", call=CallHandle(), then_listen=True)
    began = time.monotonic()
    result = engine.speak("Another session")
    assert time.monotonic() - began >= 0.1  # it waited out the hold
    assert result.interrupted_by == "barge_in"  # and then ran


def test_a_play_gives_up_while_the_engine_is_held(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _barge_in_engine(monkeypatch)
    engine.speak("Hello there", call=CallHandle(), then_listen=True)
    assert engine.play(b"\0\0", sample_rate=24_000, wait_s=0.02) is False


def test_then_listen_needs_a_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _ = _engine(monkeypatch)
    with pytest.raises(ValueError, match="handle"):
        engine.speak("Hello", then_listen=True)


def test_closing_while_a_call_waits_for_its_turn_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, speaker = _engine(monkeypatch)
    started = threading.Event()
    _hold_speak(monkeypatch, speaker, started)
    errors: list[BaseException] = []

    def listen() -> None:
        try:
            engine.listen()
        except RuntimeError as e:
            errors.append(e)

    speaking = threading.Thread(target=lambda: engine.speak("Hi"))
    speaking.start()
    assert started.wait(timeout=5)
    waiting = threading.Thread(target=listen)
    waiting.start()
    _wait_registered(engine, 2)
    engine.close()
    speaking.join(timeout=5)
    waiting.join(timeout=5)
    assert len(errors) == 1


def test_play_closes_the_sink_when_it_fails_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _RecordingSink()
    engine, _ = _play_engine(monkeypatch, sink)

    def broken() -> None:
        sink.calls.append(("start", None))
        raise OSError("device busy")

    monkeypatch.setattr(sink, "start", broken)
    with pytest.raises(OSError, match="device busy"):
        engine.play(b"\0\0", sample_rate=24_000)
    assert sink.calls == [("start", None), ("finish", False)]
    assert engine.state == "idle"


def test_play_refuses_a_negative_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _RecordingSink()
    engine, _ = _play_engine(monkeypatch, sink)
    with pytest.raises(ValueError, match="wait_s"):
        engine.play(b"\0\0", sample_rate=24_000, wait_s=-1)
    assert sink.calls == []
