from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

import httpx
import pytest
from fishaudio.exceptions import APIError, AuthenticationError, RateLimitError, WebSocketError
from wire_helpers import (
    RecordingSink,
    ScriptedSocket,
    install_fish_audio,
    make_run,
    play_stream,
)

from fish_audio_suite_kit import (
    CueStyle,
    FishAuthError,
    FishRateLimitError,
)
from fish_audio_suite_voice.session.cancel import is_cancel_noise
from fish_audio_suite_voice.tts.live_socket import LiveSocket
from fish_audio_suite_voice.tts.speaker import FishSpeaker
from fish_audio_suite_voice.tts.text import WholeText, text_events
from fish_audio_suite_voice.tts.turn import run_on_tts_loop, run_turn
from fish_audio_suite_voice.tts.websocket import TtsResult


def test_run_turn_closes_the_sink_when_start_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = ScriptedSocket()

    class _Boom(RecordingSink):
        def __init__(self) -> None:
            super().__init__()
            self.opened = False
            self.finished = False

        def start(self) -> None:
            self.opened = True
            raise RuntimeError("dac")

        def finish(self, *, kill: bool = False) -> None:
            del kill
            self.finished = True

    run, _sink = make_run()
    sink = _Boom()

    with pytest.raises(RuntimeError, match="dac"):
        asyncio.run(
            run_turn(
                run.spec, WholeText("hello", 40, CueStyle()), sink, threading.Event(), socket=socket
            )
        )
    assert sink.opened is True
    assert sink.finished is True
    assert socket.streams == 0


def test_run_turn_closes_the_client_when_finish_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = ScriptedSocket()

    class _FinishBoom(RecordingSink):
        def finish(self, *, kill: bool = False) -> None:
            del kill
            raise RuntimeError("disk")

    run, _sink = make_run()

    with pytest.raises(RuntimeError, match="disk"):
        asyncio.run(
            run_turn(
                run.spec,
                WholeText("hello", 40, CueStyle()),
                _FinishBoom(),
                threading.Event(),
                socket=socket,
            )
        )
    assert socket.closed == 1


def test_run_turn_stops_when_the_api_key_cannot_be_a_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[object] = []

    async def no_connect(url: str, **kwargs: Any) -> Any:
        opened.append(url)

    monkeypatch.setattr("fish_audio_suite_voice.tts.live_socket.connect", no_connect)
    run, sink = make_run()
    spec = replace(run.spec, api_key="sk-\nbad")

    result = asyncio.run(
        run_turn(spec, WholeText("hello", 40, CueStyle()), sink, threading.Event())
    )
    assert opened == []
    assert result.error_status == 401
    assert isinstance(result.error, FishAuthError)
    assert result.error.status == 401
    assert not result.error.retryable
    assert result.got_audio is False


def test_run_turn_retries_before_audio_and_stops_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    socket = ScriptedSocket([RateLimitError(429, "slow", None)], [b"abcd"])
    monkeypatch.setattr("fish_audio_suite_voice.session.pause.asyncio.sleep", fake_sleep)
    run, sink = make_run()

    result = asyncio.run(
        run_turn(
            run.spec, WholeText("hello", 40, CueStyle()), sink, threading.Event(), socket=socket
        )
    )
    assert socket.streams == 2
    # Jitter: half to all of the 2**0 base.
    assert 0.5 <= sum(slept) <= 1.0
    assert result.got_audio is True
    assert result.spoken_so_far == "hello"

    slept.clear()
    socket = ScriptedSocket([b"abcd", RateLimitError(429, "slow", None)])
    run, sink = make_run()
    failed = asyncio.run(
        run_turn(
            run.spec, WholeText("hello", 40, CueStyle()), sink, threading.Event(), socket=socket
        )
    )
    assert socket.streams == 1
    assert slept == []
    assert failed.error_status == 429
    assert isinstance(failed.error, FishRateLimitError)
    assert failed.error.retryable
    assert failed.got_audio is True

    # About 0.4 s at 44.1 kHz int16, enough for the first word only.
    socket = ScriptedSocket([b"\x00" * 33_075, WebSocketError("dropped")])
    run, sink = make_run()
    dropped = asyncio.run(
        run_turn(
            run.spec,
            WholeText("hello there friend", 40, CueStyle()),
            sink,
            threading.Event(),
            socket=socket,
        )
    )
    assert socket.streams == 1
    assert dropped.error_status is None
    assert dropped.error is None
    assert dropped.got_audio is True
    assert dropped.spoken_so_far == "hello"


def test_retry_backoff_does_not_replay_after_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancel = threading.Event()
    socket = ScriptedSocket([RateLimitError(429, "slow", None)])

    async def fake_sleep(_seconds: float) -> None:
        cancel.set()

    monkeypatch.setattr("fish_audio_suite_voice.session.pause.asyncio.sleep", fake_sleep)
    run, sink = make_run()

    result = asyncio.run(
        run_turn(run.spec, WholeText("hello", 40, CueStyle()), sink, cancel, socket=socket)
    )
    assert socket.streams == 1
    assert result.cancelled is True
    assert result.error_status is None
    assert result.got_audio is False
    assert result.spoken_so_far == ""


def test_a_keyboard_interrupt_in_a_turn_is_not_treated_as_a_fish_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, sink = make_run()
    socket = ScriptedSocket([KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(
            run_turn(
                run.spec,
                text_events("hi", run.cancel, 40, style=CueStyle()),
                sink,
                run.cancel,
                socket=socket,
            )
        )
    assert socket.streams == 1


def test_the_tts_loop_raises_a_keyboard_interrupt_and_keeps_running() -> None:
    async def interrupted() -> TtsResult:
        raise KeyboardInterrupt

    async def fine() -> TtsResult:
        return TtsResult(
            "ok",
            0,
            got_audio=False,
            cancelled=False,
            tts_first_audio_ms=None,
            tts_first_text_ms=None,
        )

    with pytest.raises(KeyboardInterrupt):
        run_on_tts_loop(interrupted())
    # The loop survived, so the next turn runs instead of waiting forever.
    assert run_on_tts_loop(fine()).spoken_so_far == "ok"


def _fail_every_attempt(
    monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> tuple[ScriptedSocket, Any]:
    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("fish_audio_suite_voice.session.pause.asyncio.sleep", no_wait)
    socket = ScriptedSocket([error])
    run, sink = make_run()
    result = asyncio.run(
        run_turn(
            run.spec, WholeText("hello", 40, CueStyle()), sink, threading.Event(), socket=socket
        )
    )
    return socket, result


def test_a_rate_limit_is_retried_and_a_bad_key_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    socket, limited = _fail_every_attempt(monkeypatch, RateLimitError(429, "slow down", None))
    assert socket.streams > 1
    assert limited.error_status == 429
    assert limited.error_message == "slow down"
    socket, refused = _fail_every_attempt(
        monkeypatch, AuthenticationError(401, "Invalid Token", None)
    )
    assert socket.streams == 1
    assert refused.error_status == 401
    assert refused.error_message == "Invalid Token"
    assert isinstance(refused.error, FishAuthError)
    assert not refused.error.retryable


def test_a_cancel_scope_error_before_audio_is_teardown_noise_not_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    err = RuntimeError("Attempted to exit cancel scope in a different task than it was entered in")
    assert is_cancel_noise(err)
    socket, result = _fail_every_attempt(monkeypatch, err)
    assert socket.streams == 1  # not retried
    assert result.error is None
    assert result.error_status is None
    assert result.error_message is None
    assert result.got_audio is False


class _FailingSink(RecordingSink):
    """Raises ``error`` from ``stage`` (start, write or finish), after ``cancel`` is set if given."""

    def __init__(self, stage: str, error: Exception, cancel: threading.Event | None = None) -> None:
        super().__init__()
        self.stage = stage
        self.error = error
        self.cancel = cancel
        self.finished = False

    def _maybe_fail(self, stage: str) -> None:
        if stage == self.stage:
            if self.cancel is not None:
                self.cancel.set()
            raise self.error

    def start(self) -> None:
        self._maybe_fail("start")

    def write(self, chunk: bytes) -> None:
        self._maybe_fail("write")
        super().write(chunk)

    def finish(self, *, kill: bool = False) -> None:
        self.finished = True
        self._maybe_fail("finish")


@pytest.mark.parametrize("stage", ["start", "write", "finish"])
@pytest.mark.parametrize("error", [RuntimeError("device gone"), OSError("disk full")])
@pytest.mark.parametrize("streamed", [False, True])
def test_an_error_the_sink_raises_reaches_the_caller(
    monkeypatch: pytest.MonkeyPatch, stage: str, error: Exception, streamed: bool
) -> None:
    # A RuntimeError from the sink used to come back as a silent turn, and a failed write
    # as a Fish error in the result. Both now raise, as the speak docstring says.
    install_fish_audio(monkeypatch, [b"\x00\x00" * 800] * 2)
    tts = FishSpeaker(api_key="k", voice_id="v")
    sink = _FailingSink(stage, error)

    def speak() -> object:
        if streamed:
            return tts.speak_stream(["Hello there ", "friend."], sink)
        return tts.speak("Hello there friend.", sink)

    with pytest.raises(type(error), match=str(error)):
        speak()
    assert sink.finished is True


def test_a_sink_error_while_the_turn_is_cancelled_ends_it_quietly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fish_audio(monkeypatch, [b"\x00\x00" * 800] * 2)
    tts = FishSpeaker(api_key="k", voice_id="v")
    cancel = threading.Event()
    sink = _FailingSink("write", RuntimeError("stream closed"), cancel=cancel)
    result = tts.speak("Hello there friend.", sink, cancel=cancel)
    assert result.cancelled is True
    assert result.error is None
    assert result.error_message is None
    assert "stream closed" not in capsys.readouterr().err


async def _hanging_audio() -> AsyncIterator[bytes]:
    """One chunk, then a websocket that never sends again."""
    yield b"\x01\x02"
    await asyncio.sleep(30)
    yield b"\x03\x04"


class _SignallingSink(RecordingSink):
    """Records chunks and sets ``written`` on the loop after each, from any thread."""

    def __init__(self, loop: asyncio.AbstractEventLoop, written: asyncio.Event) -> None:
        super().__init__()
        self._loop = loop
        self._written = written

    def write(self, chunk: bytes) -> None:
        super().write(chunk)
        self._loop.call_soon_threadsafe(self._written.set)


def test_a_timeout_around_a_turn_is_not_swallowed() -> None:
    # The turn's cancel flag is never set, so the CancelledError the timeout throws in
    # is not the turn's own: it must reach asyncio.timeout, which turns it into TimeoutError.
    sinks: list[_SignallingSink] = []

    async def main() -> None:
        written = asyncio.Event()
        sink = _SignallingSink(asyncio.get_running_loop(), written)
        sinks.append(sink)
        # The deadline moves to the moment the first chunk is played, so a slow runner
        # cannot hit it before the chunk. The 10 s ceiling only ends a turn that never
        # plays one, which then fails on the chunks below instead of hanging.
        async with asyncio.timeout(10) as deadline:

            async def expire_after_first_chunk() -> None:
                await written.wait()
                deadline.reschedule(asyncio.get_running_loop().time())

            expiry = asyncio.create_task(expire_after_first_chunk())
            try:
                await play_stream(_hanging_audio(), sink, threading.Event())
            finally:
                expiry.cancel()

    with pytest.raises(TimeoutError):
        asyncio.run(main())
    assert sinks[0].chunks == [b"\x01\x02"]


def test_an_outer_task_cancel_reaches_the_caller() -> None:
    played = threading.Event()

    class SignalOnWrite(RecordingSink):
        def write(self, chunk: bytes) -> None:
            super().write(chunk)
            played.set()

    sink = SignalOnWrite()

    async def main() -> None:
        task = asyncio.ensure_future(play_stream(_hanging_audio(), sink, threading.Event()))
        # The sink writes on a worker thread, so wait for it off the loop.
        assert await asyncio.to_thread(played.wait, 5.0)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main())
    assert sink.chunks == [b"\x01\x02"]


def test_the_turns_own_cancel_ends_a_hanging_stream_quietly() -> None:
    cancel = threading.Event()

    class CancelOnFirstChunk(RecordingSink):
        def write(self, chunk: bytes) -> None:
            super().write(chunk)
            cancel.set()

    sink = CancelOnFirstChunk()

    async def main() -> tuple[TtsResult, int]:
        result, socket = await asyncio.wait_for(play_stream(_hanging_audio(), sink, cancel), 5.0)
        return result, socket.closed

    result, closed = asyncio.run(main())
    assert result.cancelled is True
    assert result.error is None
    assert result.error_message is None
    assert sink.chunks == [b"\x01\x02"]
    assert closed >= 1


def test_the_socket_accepts_audio_messages_of_a_megabyte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fish sent about 1 MB of audio in one message for a long sentence. A client that
    # closes on a larger message failed every such reply before it played.
    opened: dict[str, Any] = {}

    class _OpenedError(Exception):
        pass

    async def fake_connect(url: str, **kwargs: Any) -> Any:
        del url
        opened.update(kwargs)
        raise _OpenedError

    monkeypatch.setattr("fish_audio_suite_voice.tts.live_socket.connect", fake_connect)
    run, _sink = make_run()
    socket = LiveSocket({})

    async def first_chunk() -> None:
        async for _chunk in socket.stream(
            text_events("hello", threading.Event(), 40, style=CueStyle()), run.spec
        ):
            break

    with pytest.raises(_OpenedError):
        asyncio.run(first_chunk())
    asyncio.run(socket.close())
    assert opened["max_size"] >= 4 * 1024 * 1024


def _refused(status: int, headers: dict[str, str] | None = None) -> APIError:
    """What the socket raises when Fish refuses the upgrade: the status and its headers."""
    return APIError(status, httpx.codes.get_reason_phrase(status), headers=headers or {})


def test_a_refused_socket_with_a_bad_key_is_a_key_failure_and_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # It came back with no status, so a wrong key looked like a passing glitch.
    socket, refused = _fail_every_attempt(monkeypatch, _refused(401))
    assert socket.streams == 1
    assert refused.error_status == 401
    assert isinstance(refused.error, FishAuthError)
    assert refused.fatal


def test_a_refused_socket_rate_limited_waits_what_fish_asked_and_tries_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("fish_audio_suite_voice.session.pause.asyncio.sleep", fake_sleep)
    socket = ScriptedSocket([_refused(429, {"Retry-After": "4"})], [b"abcd"])
    run, sink = make_run()
    result = asyncio.run(
        run_turn(
            run.spec, WholeText("hello", 40, CueStyle()), sink, threading.Event(), socket=socket
        )
    )
    assert socket.streams == 2
    assert sum(slept) >= 4.0  # waited in short slices, so a cancel can cut in
    assert result.got_audio is True


def test_a_plain_token_generator_that_waits_does_not_stall_the_tts_loop() -> None:
    from fish_audio_suite_voice.tts.text import as_async

    unblocked = threading.Event()

    def tokens() -> Any:
        yield "Hello "
        # Waits for work on the same loop, as a generator fed by another speaker's turn might.
        assert unblocked.wait(2), "the loop was stalled by the generator"
        yield "there."

    async def scene() -> list[str]:
        async def other_work() -> None:
            await asyncio.sleep(0.01)
            unblocked.set()

        helper = asyncio.create_task(other_work())
        pieces = [piece async for piece in as_async(tokens())]
        await helper
        return pieces

    assert asyncio.run(scene()) == ["Hello ", "there."]


@pytest.mark.skipif(
    sys.platform == "win32", reason="os.kill with SIGINT terminates the process on Windows"
)
def test_ctrl_c_while_waiting_on_a_turn_cancels_it_on_the_tts_loop() -> None:
    import os
    import signal

    started, cancelled = threading.Event(), threading.Event()

    async def forever() -> TtsResult:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("unreachable")

    # The waits are tripwires for a hang, not budgets: under a parallel run with coverage,
    # a busy machine can take seconds to schedule the TTS loop. Ctrl+C goes only to a turn
    # that started. Sent later, it would interrupt whichever test runs next; a turn that
    # never starts instead fails here through pytest-timeout.
    def press_ctrl_c() -> None:
        if started.wait(10):
            os.kill(os.getpid(), signal.SIGINT)  # what Ctrl+C sends

    threading.Thread(target=press_ctrl_c, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        run_on_tts_loop(forever())
    assert cancelled.wait(10)


def test_a_turn_cancelled_before_the_loop_starts_it_never_runs() -> None:
    import concurrent.futures

    from fish_audio_suite_voice.tts.turn import (
        _start_turn,  # pyright: ignore[reportPrivateUsage]
    )

    ran = False

    async def turn() -> TtsResult:
        nonlocal ran
        ran = True
        raise AssertionError("unreachable")

    async def scene() -> None:
        done: concurrent.futures.Future[Any] = concurrent.futures.Future()
        done.cancel()  # Ctrl+C landed while the turn was being handed over
        _start_turn(turn(), done)
        await asyncio.sleep(0)

    asyncio.run(scene())
    assert not ran


def test_a_turn_cancelled_as_it_starts_is_cancelled_on_its_loop() -> None:
    import concurrent.futures

    from fish_audio_suite_voice.tts.turn import (
        _start_turn,  # pyright: ignore[reportPrivateUsage]
    )

    started, cancelled = asyncio.Event(), False

    async def turn() -> TtsResult:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled = True
            raise
        raise AssertionError("unreachable")

    async def scene() -> None:
        done: concurrent.futures.Future[Any] = concurrent.futures.Future()
        _start_turn(turn(), done)
        await started.wait()
        done.cancel()  # Ctrl+C right after the TTS thread started the turn
        for _ in range(10):
            await asyncio.sleep(0)
        # Checked here: once scene returns, asyncio.run cancels every pending task itself.
        assert cancelled

    asyncio.run(scene())


def test_a_custom_iterable_that_blocks_is_read_off_the_tts_loop_too() -> None:
    from fish_audio_suite_voice.tts.text import as_async

    unblocked = threading.Event()

    class _Lazy:
        """Not a generator: an iterable whose iterator waits for each piece."""

        def __iter__(self) -> Any:
            assert unblocked.wait(2), "the loop was stalled by the iterable"
            return iter(["Hello."])

    async def scene() -> list[str]:
        async def other_work() -> None:
            await asyncio.sleep(0.01)
            unblocked.set()

        helper = asyncio.create_task(other_work())
        pieces = [piece async for piece in as_async(_Lazy())]
        await helper
        return pieces

    assert asyncio.run(scene()) == ["Hello."]
