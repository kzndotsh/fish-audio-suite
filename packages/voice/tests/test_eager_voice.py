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
    install_gate(monkeypatch)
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
