"""The reply's voice made at Fish's early end of turn, held, then played or thrown away."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import replace

import pytest
from session_fakes import make_ctx, make_result
from voice_fakes import install_gate, set_tts

from fish_audio_suite_voice.asr.outcome import HeardLine
from fish_audio_suite_voice.config.tune import SttTune
from fish_audio_suite_voice.llm import reply
from fish_audio_suite_voice.llm.eager_voice import EagerVoice
from fish_audio_suite_voice.llm.reply import start_reply_early, stream_turn
from fish_audio_suite_voice.session.state import DuplexContext
from fish_audio_suite_voice.tts import held_sink
from fish_audio_suite_voice.tts.held_sink import HeldSink
from fish_audio_suite_voice.tts.playback import PlaybackSink, StdoutSink
from fish_audio_suite_voice.tts.websocket import TtsResult


class _Recorder:
    """A sink that keeps what it was given, and when it was started and finished."""

    audio_format = "pcm"

    def __init__(self) -> None:
        self.events: list[str] = []
        self.audio = bytearray()

    def start(self) -> None:
        self.events.append("start")

    def write(self, chunk: bytes) -> None:
        self.audio += chunk

    def finish(self, *, kill: bool = False) -> None:
        self.events.append("kill" if kill else "finish")

    def bytes_played(self) -> int:
        return len(self.audio)


@pytest.fixture(autouse=True)
def _flush_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # The flush runs on the TTS loop's thread in a session. Here it runs where it is asked.
    monkeypatch.setattr(held_sink, "call_on_tts_loop", lambda callback: callback())


def test_audio_is_held_then_played_in_order_once_released() -> None:
    held = HeldSink(StdoutSink(), wait_s=1.0)
    real = _Recorder()
    started: list[bool] = []
    held.start()
    held.write(b"one ")
    held.first_audio()
    assert real.audio == b""
    assert held.bytes_played() == 0
    held.release(real, lambda: started.append(True))
    held.write(b"two")
    held.finish()
    assert bytes(real.audio) == b"one two"
    assert real.events == ["start", "finish"]
    assert started == [True]  # the reply's first audio is when it starts playing
    assert held.bytes_played() == len(b"one two")


def test_dropped_audio_is_never_played() -> None:
    held = HeldSink(StdoutSink(), wait_s=5.0)
    held.write(b"wrong words")
    held.drop()
    began = time.monotonic()
    held.finish()
    assert time.monotonic() - began < 1.0  # dropped: nothing to wait for
    assert held.bytes_played() == 0


def test_a_reply_spoken_in_full_before_the_turn_is_confirmed_waits_and_then_plays() -> None:
    held = HeldSink(StdoutSink(), wait_s=5.0)
    real = _Recorder()
    held.write(b"short reply")
    threading.Timer(0.05, held.release, args=(real, None)).start()
    held.finish()  # the TTS turn ends only once the audio has played
    assert bytes(real.audio) == b"short reply"
    assert real.events == ["start", "finish"]


def test_audio_nobody_takes_is_dropped_after_the_wait() -> None:
    held = HeldSink(StdoutSink(), wait_s=0.05)
    held.write(b"orphan")
    held.finish()
    assert held.bytes_played() == 0


def test_the_tone_is_chosen_for_the_sink_a_held_one_stands_for() -> None:
    held = HeldSink(StdoutSink(), wait_s=1.0)
    assert held.stands_for.__class__ is StdoutSink
    assert held.audio_format == "pcm"


# A stream turn that takes over the voice spoken early, or speaks its own.


async def _reply_tokens(*_a: object, **_k: object) -> AsyncIterator[str]:
    for token in ("Sure, ", "here it is."):
        yield token
        await asyncio.sleep(0)


def _eager_ctx() -> DuplexContext:
    ctx = make_ctx(_reply_tokens)
    config = replace(
        ctx.config,
        stream_tts=True,
        stt=SttTune(provider="fish-realtime", eager_eot_threshold=0.5, eager_tts=True),
    )
    return replace(ctx, config=config)


def _fake_fish(monkeypatch: pytest.MonkeyPatch, ctx: DuplexContext) -> list[str]:
    """Stand in for Fish TTS: each turn writes one chunk per token, as run_turn would."""
    turns: list[str] = []

    def speak_stream(
        deltas: AsyncIterator[str],
        sink: PlaybackSink,
        *,
        cancel: threading.Event,
        on_first_audio: Callable[[], None] | None = None,
        **_kw: object,
    ) -> TtsResult:
        async def drain() -> str:
            spoken = ""
            sink.start()
            try:
                async for token in deltas:
                    if not spoken and on_first_audio is not None:
                        on_first_audio()
                    spoken += token
                    sink.write(token.encode())
            finally:
                sink.finish(kill=cancel.is_set())
            return spoken

        text = asyncio.run(drain())
        turns.append(text)
        return make_result(text, bytes_played=sink.bytes_played(), got_audio=bool(text))

    set_tts(monkeypatch, ctx.tts, speak_stream=speak_stream)
    return turns


def _run_turn(ctx: DuplexContext, early_words: str, said: str) -> None:
    async def run() -> None:
        start_reply_early(ctx, early_words)
        await asyncio.sleep(0.1)  # Fish speaks the early reply into the held sink meanwhile
        ctx.chat.history.add_user_line(said)
        await stream_turn(
            ctx,
            HeardLine("line", text=said, started=time.perf_counter()),
            threading.Event(),
            asyncio.Event(),
        )

    asyncio.run(asyncio.wait_for(run(), 10))


def test_a_confirmed_turn_plays_the_voice_made_early_without_a_second_fish_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _eager_ctx()
    install_gate(monkeypatch)
    turns = _fake_fish(monkeypatch, ctx)
    played = _Recorder()
    monkeypatch.setattr(reply, "_reply_sink", lambda *_a, **_k: played)
    _run_turn(ctx, "can you hear me", "Can you hear me?")
    assert turns == ["Sure, here it is."]  # one Fish turn, started at the early end of turn
    assert bytes(played.audio) == b"Sure, here it is."
    assert played.events == ["start", "finish"]


def test_changed_words_drop_the_early_voice_and_speak_the_reply_fresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _eager_ctx()
    install_gate(monkeypatch)
    turns = _fake_fish(monkeypatch, ctx)
    played = _Recorder()
    monkeypatch.setattr(reply, "_reply_sink", lambda *_a, **_k: played)
    warmed: list[bool] = []
    monkeypatch.setattr(type(ctx.tts), "warm", lambda _self: warmed.append(True))
    _run_turn(ctx, "can you", "Can you hear me now?")
    # The early voice was spoken but never played; the reply was spoken again for the words.
    assert len(turns) == 2
    # Cutting the early voice closed its socket, so the next one was opened at once.
    assert warmed
    assert bytes(played.audio) == b"Sure, here it is."


def test_an_early_voice_made_without_the_turns_tone_is_dropped_and_spoken_fresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _eager_ctx()
    install_gate(monkeypatch)
    turns = _fake_fish(monkeypatch, ctx)
    played = _Recorder()
    monkeypatch.setattr(reply, "_reply_sink", lambda *_a, **_k: played)

    async def run() -> None:
        start_reply_early(ctx, "can you hear me")  # the laugh came after the early end of turn
        await asyncio.sleep(0.1)
        ctx.chat.history.add_user_line("Can you hear me?")
        heard = HeardLine(
            "line", text="Can you hear me?", started=time.perf_counter(), tone=("laughs",)
        )
        await stream_turn(ctx, heard, threading.Event(), asyncio.Event())

    asyncio.run(asyncio.wait_for(run(), 10))
    assert len(turns) == 2  # the early voice was not played for a turn heard with a laugh
    assert bytes(played.audio) == b"Sure, here it is."


def test_without_the_setting_nothing_is_spoken_early(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _eager_ctx()
    ctx = replace(ctx, config=replace(ctx.config, stt=replace(ctx.config.stt, eager_tts=False)))
    install_gate(monkeypatch)
    turns = _fake_fish(monkeypatch, ctx)

    async def run() -> None:
        start_reply_early(ctx, "can you hear me")
        await asyncio.sleep(0.1)
        assert ctx.chat.speculation is not None
        assert ctx.chat.speculation.voice is None
        ctx.chat.speculation.cancel()

    asyncio.run(run())
    assert turns == []


# FISH_VOICE_EAGER_PLAY: the early voice plays at once instead of being held.


def _playing_ctx(tokens: Callable[..., AsyncIterator[str]] = _reply_tokens) -> DuplexContext:
    ctx = make_ctx(tokens)
    stt = SttTune(
        provider="fish-realtime", eager_eot_threshold=0.5, eager_tts=True, eager_play=True
    )
    return replace(ctx, config=replace(ctx.config, stream_tts=True, stt=stt))


def test_the_early_voice_plays_before_the_turn_is_confirmed_and_the_turn_keeps_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _playing_ctx()
    gate = install_gate(monkeypatch)
    turns = _fake_fish(monkeypatch, ctx)
    played = _Recorder()
    monkeypatch.setattr(reply, "_reply_sink", lambda *_a, **_k: played)

    async def run() -> None:
        start_reply_early(ctx, "can you hear me")
        await asyncio.sleep(0.1)
        assert bytes(played.audio) == b"Sure, here it is."  # heard before any confirmation
        ctx.chat.history.add_user_line("Can you hear me?")
        await stream_turn(
            ctx,
            HeardLine("line", text="Can you hear me?", started=time.perf_counter()),
            threading.Event(),
            asyncio.Event(),
        )

    asyncio.run(asyncio.wait_for(run(), 10))
    assert turns == ["Sure, here it is."]
    assert played.events == ["start", "finish"]
    assert gate.armed == 1  # barge-in armed once, though the audio started before the turn


async def _slow_tokens(*_a: object, **_k: object) -> AsyncIterator[str]:
    yield "Sure, "
    await asyncio.sleep(5)
    yield "never said."


def test_the_user_carrying_on_cuts_the_early_voice_while_it_plays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _playing_ctx(_slow_tokens)
    install_gate(monkeypatch)
    _fake_fish(monkeypatch, ctx)
    played = _Recorder()
    monkeypatch.setattr(reply, "_reply_sink", lambda *_a, **_k: played)
    monkeypatch.setattr(type(ctx.tts), "warm", lambda _self: None)

    async def run() -> None:
        start_reply_early(ctx, "can you")
        await asyncio.sleep(0.1)
        assert bytes(played.audio) == b"Sure, "
        ahead = ctx.chat.speculation
        assert ahead is not None
        ahead.cancel()  # what Fish's turn_resumed does
        assert isinstance(ahead.voice, EagerVoice)
        await ahead.voice.settle()

    asyncio.run(asyncio.wait_for(run(), 10))
    assert played.events == ["start", "kill"]


# The reply's first-audio callback (barge-in arming, timing) runs exactly once, whichever of
# the early audio starting and the confirmed turn taking the voice comes second.


class _QuietFish:
    """A TTS that holds its turn open until it is cut, so only the test drives the voice."""

    def speak_stream(self, _pipe: object, _sink: object, *, cancel: threading.Event, **_k: object):
        cancel.wait(2)
        return make_result("", bytes_played=0, got_audio=False)

    def warm(self) -> None:
        pass


def _playing_voice() -> EagerVoice:
    from fish_audio_suite_voice.llm.eager_voice import PlayNow
    from fish_audio_suite_voice.llm.token_pipe import TokenPipe

    play = PlayNow(sink=lambda _cancel, _mark, _duck: _Recorder())
    return EagerVoice(_QuietFish(), StdoutSink(), TokenPipe(), play=play)  # type: ignore[arg-type]


def _count_first_audio(order: str) -> int:
    calls: list[bool] = []

    async def run() -> None:
        voice = _playing_voice()
        cancel = threading.Event()
        if order == "audio_first":
            voice._started()
            voice.take(_Recorder(), cancel, lambda: calls.append(True))
        elif order == "take_first":
            voice.take(_Recorder(), cancel, lambda: calls.append(True))
            voice._started()
        else:
            gate = threading.Barrier(2)

            def audio() -> None:
                gate.wait()
                voice._started()

            racer = threading.Thread(target=audio)
            racer.start()
            gate.wait()
            voice.take(_Recorder(), cancel, lambda: calls.append(True))
            racer.join()
        cancel.set()
        await voice.task

    asyncio.run(run())
    return len(calls)


@pytest.mark.parametrize("order", ["audio_first", "take_first"])
def test_first_audio_is_told_once_in_either_order(order: str) -> None:
    assert _count_first_audio(order) == 1


def test_first_audio_is_told_once_when_the_two_race() -> None:
    assert all(_count_first_audio("race") == 1 for _ in range(200))
