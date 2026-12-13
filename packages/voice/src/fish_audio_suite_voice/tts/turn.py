"""Fish websocket turn: retry before the first audio byte, on the TTS loop.

``run_turn`` plays one turn through the shared Fish retry loop (``session.pause.fish_retries``), and
``turn_failure`` decides which failure of an attempt is worth another one. ``run_on_tts_loop``
runs every turn on one long-lived loop, so the Fish socket a turn leaves open (``FishLink``)
is still usable by the next.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Final

import httpx
from fishaudio.exceptions import APIError, WebSocketError
from pydantic import ValidationError

from fish_audio_suite_kit import (
    FISH_RETRY_ATTEMPTS,
    ensure_trace_headers,
    retry_after_s,
    should_retry_fish_status,
)
from fish_audio_suite_voice.cli.wording import transport_failure
from fish_audio_suite_voice.logutil.debug import debug, warn
from fish_audio_suite_voice.session.cancel import (
    first_real_error,
    is_cancel_noise,
    is_own_cancel,
)
from fish_audio_suite_voice.session.pause import Retry, fish_retries
from fish_audio_suite_voice.tts.live_socket import FishBusyError, FishLink, LiveSocket
from fish_audio_suite_voice.tts.playback import PlaybackSink
from fish_audio_suite_voice.tts.text import WholeText
from fish_audio_suite_voice.tts.websocket import (
    AudioArrival,
    FishSocket,
    SentText,
    SinkError,
    TtsResult,
    TurnRun,
    TurnSpec,
    send_turn,
    tts_result,
)

# How Fish's standalone ``error`` event is worded, by ``LiveSocket`` as by the SDK
# (fish-audio-sdk 1.9.0 to 1.13.0). Fish sends it for an error in the request itself, such as an
# unknown voice, which a retry repeats. Only a concurrency refusal can pass on a later attempt.
_FISH_ERROR_EVENT: Final = "WebSocket stream failed:"

__all__ = [
    "TtsFailure",
    "call_on_tts_loop",
    "run_on_tts_loop",
    "run_turn",
    "turn_failure",
]


@dataclass(slots=True)
class _Turn:
    run: TurnRun
    socket: FishSocket
    source: WholeText | AsyncIterator[Any]

    def events(self) -> AsyncIterator[Any]:
        # A whole reply is cut afresh for each attempt. A stream can be read only once.
        if isinstance(self.source, WholeText):
            return self.source.events(self.run.cancel)
        return self.source


async def _one_attempt(turn: _Turn, attempt: int) -> Retry[None] | None:
    """Play one attempt. ``Retry`` asks for another, before any audio; None ends the turn."""
    run = turn.run
    try:
        await send_turn(turn.socket, turn.events(), run)
    except (asyncio.CancelledError, GeneratorExit):
        await turn.socket.close()
        # Quiet only for this turn's own cancel. A timeout or an outer task.cancel() goes up.
        if is_own_cancel(run.cancel):
            return None
        raise
    except SinkError as exc:
        await turn.socket.close()
        # A sink that fails is the caller's problem, not Fish's: its own error goes up,
        # as a sink that fails to open does. Torn down by a cancel, it is only noise.
        if run.cancel.is_set():
            return None
        raise exc.error from None
    except (Exception, BaseExceptionGroup) as exc:  # noqa: BLE001 - turn boundary: classified by turn_failure and reported in the result
        fate = turn_failure(
            exc, sent_text=run.sent_text, got_audio=run.audio.got_audio, cancel=run.cancel
        )
        await turn.socket.close()
        if fate.retry:
            return Retry(
                lambda: _record(run, fate.give_up()),
                retry_after=fate.retry_after,
                on_retry=lambda: warn(
                    f"[tts] retry status={fate.error_status} "
                    f"attempt={attempt + 1}/{FISH_RETRY_ATTEMPTS}"
                ),
            )
        _record(run, fate)
    return None


def _record(run: TurnRun, fate: TtsFailure) -> None:
    """Keep a failure the turn ends with, for its result."""
    run.error_status = fate.error_status
    run.error_message = fate.error_message


def _turn_headers(spec: TurnSpec, sent_text: str) -> dict[str, str]:
    extra = ensure_trace_headers(spec.trace_headers)
    debug(
        "tts.start voice={} model={} {} {}Hz latency={} speed={}{}",
        spec.voice_id[:8],
        spec.model,
        spec.audio_format,
        spec.sample_rate,
        spec.latency,
        spec.speed,
        f" chars={len(sent_text)}" if sent_text else " streaming",
    )
    return extra


async def run_turn(
    spec: TurnSpec,
    source: WholeText | AsyncIterator[Any],
    sink: PlaybackSink,
    cancel: threading.Event,
    *,
    on_first_audio: Callable[[], None] | None = None,
    socket: FishSocket | None = None,
    link: FishLink | None = None,
) -> TtsResult:
    """Play one Fish turn, retrying a retryable failure only before the first audio byte.

    Parameters
    ----------
    spec : TurnSpec
        Voice, model, and format.
    source : WholeText or AsyncIterator
        A whole shaped reply, which a failed attempt can send again, or a stream of
        text and flush events, which cannot be repeated.
    sink : PlaybackSink
        Started here and finished in ``finally``, including on cancel.
    cancel : threading.Event
        Barge-in or Ctrl+C.
    on_first_audio : Callable or None, optional
        Called once, on the websocket's thread, when the first audio chunk
        arrives. It must not block.
    socket : FishSocket or None, optional
        Where each attempt streams. A ``LiveSocket`` over ``link`` when omitted.
    link : FishLink or None, optional
        Keeps the socket open for the next turn after a clean finish. None opens one for
        this turn alone. Every turn on one link must run on the same loop.

    Returns
    -------
    TtsResult
        Spoken prefix derived from bytes actually played.

    Notes
    -----
    ``turn_failure`` decides what is retryable. The socket is closed here. The
    websocket iterator is not ``aclose()``'d; closing the socket ends it.
    """
    sent_text = source.text if isinstance(source, WholeText) else ""
    run = TurnRun(
        spec=spec,
        sink=sink,
        cancel=cancel,
        sent_text=sent_text,
        acc=SentText(),
        t0=time.perf_counter(),
        audio=AudioArrival(),
        on_first_audio=on_first_audio,
    )
    headers = _turn_headers(spec, sent_text)
    turn = _Turn(
        run=run, socket=LiveSocket(headers, link) if socket is None else socket, source=source
    )

    try:
        # start() can open the DAC and then raise. finish() still has to
        # close that stream, or the device stays busy for the next turn.
        sink.start()
        await fish_retries(lambda attempt: _one_attempt(turn, attempt), cancel.is_set)
    finally:
        try:
            sink.finish(kill=cancel.is_set())
        finally:
            # A failed file write must not skip the client close. The socket
            # would stay open until the process exits.
            await turn.socket.close()

    # Only a LiveSocket resumes, so only it can have played words twice.
    run.repeated_bytes = int(getattr(turn.socket, "repeated_bytes", 0))
    return tts_result(run)


@dataclass(frozen=True, slots=True)
class _Escaped:
    """A ``KeyboardInterrupt`` or ``SystemExit`` from a turn, carried out of the loop."""

    error: BaseException


async def _guarded(coro: Coroutine[Any, Any, TtsResult]) -> TtsResult | _Escaped:
    try:
        return await coro
    except (KeyboardInterrupt, SystemExit) as exc:
        # Raised in a task, these stop the loop itself, and every later turn would hang.
        return _Escaped(exc)


_loop_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None


def _tts_loop() -> asyncio.AbstractEventLoop:
    """Return the loop every TTS turn runs on, starting its thread on first use."""
    global _loop, _loop_thread
    with _loop_lock:
        if _loop is None or _loop_thread is None or not _loop_thread.is_alive():
            loop = asyncio.new_event_loop()
            thread = threading.Thread(target=loop.run_forever, name="fish-tts", daemon=True)
            thread.start()
            _loop, _loop_thread = loop, thread
        return _loop


def call_on_tts_loop(callback: Callable[[], object]) -> None:
    """Schedule ``callback`` on the TTS loop and return at once.

    Parameters
    ----------
    callback : Callable
        Runs on the loop's thread, where the kept Fish socket lives.
    """
    _tts_loop().call_soon_threadsafe(callback)


def _start_turn(
    coro: Coroutine[Any, Any, TtsResult], done: concurrent.futures.Future[TtsResult | _Escaped]
) -> None:
    """Start ``coro`` on the TTS loop and report its end through ``done``. Runs on the loop."""
    if done.cancelled():
        coro.close()  # Ctrl+C before the turn began: never start it
        return
    task = asyncio.get_running_loop().create_task(_guarded(coro))

    def cancel_task(future: concurrent.futures.Future[TtsResult | _Escaped]) -> None:
        if future.cancelled():
            task.get_loop().call_soon_threadsafe(task.cancel)

    def report(finished: asyncio.Task[TtsResult | _Escaped]) -> None:
        if done.cancelled():
            return
        try:
            if finished.cancelled():
                done.cancel()
            elif (error := finished.exception()) is not None:
                done.set_exception(error)
            else:
                done.set_result(finished.result())
        except concurrent.futures.InvalidStateError:
            pass  # the caller cancelled it in between

    done.add_done_callback(cancel_task)
    task.add_done_callback(report)


def run_on_tts_loop(coro: Coroutine[Any, Any, TtsResult]) -> TtsResult:
    """Run ``coro`` on the TTS loop and wait for it on the calling thread.

    Parameters
    ----------
    coro : Coroutine
        One turn, as ``FishSpeaker`` builds it.

    Returns
    -------
    TtsResult
        Whatever ``coro`` returns.

    Raises
    ------
    KeyboardInterrupt
        Raised by the turn, or on the calling thread while it waits, which cancels the turn.
        Either way the loop keeps running for the next turn. ``SystemExit`` the same.

    Notes
    -----
    The loop lives on its own daemon thread for the whole process, so the Fish socket a
    turn keeps open stays usable: a socket belongs to the loop that opened it. Turns never
    share the caller's loop, so the LLM stream is not held up. Do not call this from the
    TTS loop itself, which would wait on its own work.
    """
    done: concurrent.futures.Future[TtsResult | _Escaped] = concurrent.futures.Future()
    # Wait on a bare lock, not on ``done.result()``. Ctrl+C raises inside the wait, and a
    # Condition wait (what ``result()`` blocks in) is not safe against that: it can hang
    # while it takes its lock back. A bare lock's acquire is one C call that Ctrl+C leaves
    # cleanly.
    finished = threading.Lock()
    finished.acquire()
    done.add_done_callback(lambda _: finished.release())
    try:
        # The caller holds ``done`` before the turn is handed over, so Ctrl+C at any moment,
        # even while the TTS thread is already starting the turn, has something to cancel.
        _tts_loop().call_soon_threadsafe(_start_turn, coro, done)
        finished.acquire()
        outcome = done.result()
    except BaseException:
        # Ctrl+C on the caller's thread: the turn would go on playing on the TTS loop, and
        # keep its socket, unless it is cancelled too.
        done.cancel()
        raise
    if isinstance(outcome, _Escaped):
        raise outcome.error
    return outcome


@dataclass(frozen=True, slots=True)
class TtsFailure:
    """How one failed Fish attempt should be handled.

    Attributes
    ----------
    retry : bool
        Whether the turn should be tried again.
    error_status : int or None
        Fish HTTP status, when the failure had one.
    error_message : str or None
        Text to report. None when the failure was a barge-in.
    retry_after : float or None
        The wait Fish asked for in ``Retry-After``, in seconds, when it sent one.
    """

    retry: bool
    error_status: int | None = None
    error_message: str | None = None
    retry_after: float | None = None

    def give_up(self) -> TtsFailure:
        """Report a failure that is not tried again, and return it as final.

        Returns
        -------
        TtsFailure
            The same status and message, with ``retry`` False.
        """
        message = self.error_message or ""
        status = self.error_status
        warn(f"[tts] {status} {message}" if status is not None else f"[tts] {message}")
        return TtsFailure(retry=False, error_status=status, error_message=message)


def turn_failure(
    exc: BaseException,
    *,
    sent_text: str,
    got_audio: bool,
    cancel: threading.Event,
) -> TtsFailure:
    """Decide whether a Fish exception can be retried.

    Parameters
    ----------
    exc : BaseException
        Error from one attempt. Exception groups are unwrapped to the first real error.
    sent_text : str
        Text available to replay. Empty blocks a retry.
    got_audio : bool
        True after the first audio byte. Retries stop there so the listener
        does not hear the sentence twice.
    cancel : threading.Event
        When set, the failure is a barge-in, not a retry.

    Returns
    -------
    TtsFailure
        ``retry`` is True only for a 429, a 5xx, a websocket error or a failed
        connection, before audio, with text to replay. Fish's own ``error`` event is
        retried only for a concurrency refusal: any other names a fault in the request. Whether an attempt is left is
        ``fish_retries``'s call: it gives up (``TtsFailure.give_up``) after the last.
    """
    root = first_real_error(exc)
    retry, status, message, retry_after = _classify_fish_exc(root)
    if cancel.is_set() or (is_cancel_noise(root) and not got_audio):
        return TtsFailure(retry=False)
    # The socket died after audio started, and the turn was not cancelled.
    # Recording the unplayed tail makes the next turn assume it was heard.
    if is_cancel_noise(root):
        error_message = str(root)
        warn(f"[tts] {error_message}")
        return TtsFailure(retry=False, error_message=error_message)
    fate = TtsFailure(
        retry=True,
        error_status=status,
        error_message=message or str(root),
        retry_after=retry_after,
    )
    if retry and sent_text and not got_audio:
        return fate
    return fate.give_up()


def _classify_fish_exc(exc: BaseException) -> tuple[bool, int | None, str, float | None]:
    """Return whether to retry, the status, the message and the ``Retry-After`` wait."""
    if is_cancel_noise(exc):
        return False, None, "", None
    if isinstance(exc, APIError):
        retry_after = retry_after_s(exc.headers)
        return should_retry_fish_status(exc.status), exc.status, exc.message, retry_after
    if isinstance(exc, ValidationError):
        # A TTSConfig value the SDK refuses before any request. The SDK's own
        # ValidationError is never raised.
        return False, 400, str(exc), None
    if isinstance(exc, FishBusyError):
        return True, None, str(exc), None
    if isinstance(exc, WebSocketError):
        message = str(exc)
        refused = message.startswith(_FISH_ERROR_EVENT) and "concurren" not in message.lower()
        return not refused, None, message, None
    if isinstance(exc, httpx.RequestError):
        failure = transport_failure(exc)
        return True, failure.status, failure.message, None
    return False, None, str(exc), None
