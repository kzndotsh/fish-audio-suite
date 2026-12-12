"""Fish's realtime TTS websocket, kept open between turns.

Fish keeps the socket open after a session ends with ``finish`` (reason ``stop``), and the
next session on it starts sooner: on 2026-12-03, ``drama-3`` gave its first audio about
300 ms sooner from the first text, and about 575 ms sooner counting the connect. A
``FishLink`` holds that one idle socket for a speaker. ``LiveSocket`` runs one attempt of
one turn on it and gives it back only after a clean finish. A barge-in, an error, or any
session that did not finish closes it, so a socket is never reused mid-session.

The messages are the SDK's own (``StartEvent``, ``TextEvent``, ``FlushEvent``,
``CloseEvent``), MessagePacked as the SDK sends them, and a failure is raised as the SDK
raises it, so ``turn_failure`` classifies both paths alike. A socket lives on the loop
that opened it, so every turn of one speaker must run on the same loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import httpx
import ormsgpack
from fishaudio.exceptions import APIError, AuthenticationError, WebSocketError
from fishaudio.types import CloseEvent, FlushEvent, StartEvent, TextEvent, TTSRequest
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.protocol import State

from fish_audio_suite_kit import is_header_safe
from fish_audio_suite_voice.asr.turn_stream import tls_context
from fish_audio_suite_voice.logutil.debug import debug, trace
from fish_audio_suite_voice.logutil.meta import ws_event_view
from fish_audio_suite_voice.session.cancel import reap
from fish_audio_suite_voice.tts.websocket import TurnSpec

__all__ = ["FishBusyError", "FishLink", "LiveSocket", "socket_key", "start_request"]

_LIVE_PATH: Final = "/v1/tts/live"
_OPEN_TIMEOUT_S: Final = 10.0
# A barge-in closes the socket. Waiting long for Fish's close frame would hold the turn.
_CLOSE_TIMEOUT_S: Final = 1.0
# One audio message of a long sentence is larger than websockets' 1 MiB default.
_MAX_MESSAGE_BYTES: Final = 16 * 1024 * 1024
# The first two are worded as the SDK words them (fish-audio-sdk 1.9.0 to 1.13.0), and
# ``turn_failure`` reads the first. The SDK words a dropped socket differently.
_ERROR_EVENT: Final = "WebSocket stream failed: {}"
_FINISH_ERROR: Final = "WebSocket stream ended with error"
_DROPPED: Final = "WebSocket disconnected unexpectedly"


class FishBusyError(WebSocketError):
    """Fish refused the session because the account is at its concurrency limit.

    Raised for an ``error`` event that carries ``max_concurrency``. The session can be
    sent again once another one ends.
    """


def start_request(spec: TurnSpec) -> dict[str, Any]:
    """Return the start event for ``spec``, as the SDK builds it, ready to MessagePack.

    Parameters
    ----------
    spec : TurnSpec
        Voice and audio settings for the turn.

    Returns
    -------
    dict
        ``StartEvent(request=TTSRequest(...)).model_dump()``: every ``TTSConfig`` field,
        empty text, and the voice as ``reference_id``.
    """
    # Every TTSConfig field is a TTSRequest field of the same name.
    fields = {**spec.config.model_dump(), "text": "", "reference_id": spec.voice_id}
    return StartEvent(request=TTSRequest.model_validate(fields)).model_dump()


def _ws_url(base_url: str) -> str:
    scheme, sep, rest = base_url.partition("://")
    secure = {"https": "wss", "http": "ws"}.get(scheme.lower(), scheme)
    return f"{secure}{sep}{rest}{_LIVE_PATH}" if sep else f"wss://{base_url}{_LIVE_PATH}"


@dataclass(frozen=True, slots=True)
class _Key:
    """What a socket was opened with. A turn with another key cannot use it."""

    url: str
    token: str
    model: str


@dataclass(slots=True)
class _Conn:
    key: _Key
    ws: ClientConnection
    since: float = field(default_factory=time.monotonic)  # opened, or last given back

    @property
    def open(self) -> bool:
        return self.ws.state is State.OPEN


@dataclass(slots=True)
class _Outbox:
    """Frames already sent this turn, and whether the text has ended, for a resend."""

    sent: list[bytes] = field(default_factory=list[bytes])
    ended: bool = False


async def _close(conn: _Conn) -> None:
    # A socket that is already gone, or a close frame Fish never answers, is not an error.
    with contextlib.suppress(Exception):
        await conn.ws.close()


class FishLink:
    """The idle Fish TTS socket one speaker reuses, or none.

    Notes
    -----
    Holds at most one socket. ``take`` hands it out, or opens a new one, and ``give_back``
    returns it after a clean finish. A second turn that runs while the first holds the
    socket opens its own, and only one of the two is kept.
    """

    def __init__(self) -> None:
        self._idle: _Conn | None = None
        self._warming: asyncio.Future[None] | None = None

    def warm(self, key: _Key) -> None:
        """Open a socket for ``key`` in the background and keep it idle, unless one is.

        Parameters
        ----------
        key : _Key
            Address, key and model, from ``socket_key``.

        Notes
        -----
        Call it on the loop the turns run on. The first turn, and the turn after a barge-in
        closed the socket, then skip the connect (about 300 ms). A ``take`` while the socket
        is still opening waits for it. A socket that fails to open is only logged: the turn
        opens its own as before.
        """
        if self._warming is not None and not self._warming.done():
            return
        if self._idle is not None and self._idle.open:
            return
        self._warming = asyncio.ensure_future(self._open_idle(key))

    async def _open_idle(self, key: _Key) -> None:
        try:
            conn = await _open(key, {})
        except Exception as exc:  # noqa: BLE001 - a warm-up that fails only costs the turn its head start
            debug("tts.socket warm failed {}: {}", type(exc).__name__, exc)
            return
        await self.give_back(conn)

    async def take(self, key: _Key, headers: Mapping[str, str]) -> tuple[_Conn, bool]:
        """Return an open socket for ``key`` and whether it was reused.

        Parameters
        ----------
        key : _Key
            Address, key and model the socket must have been opened with.
        headers : Mapping
            Sent on the upgrade when a socket is opened, such as the trace headers.

        Returns
        -------
        tuple
            The socket and True when it is the idle one, or a new socket and False.
        """
        warming = self._warming
        if warming is not None and not warming.done():
            # The socket opening in the background comes sooner than a new one would.
            began = time.perf_counter()
            try:
                await asyncio.shield(warming)
            except Exception as exc:  # noqa: BLE001 - a new socket is opened below
                debug("tts.socket warm-up failed while waited on: {}", type(exc).__name__)
            debug(
                "tts.socket waited {:.0f}ms for the warm-up", (time.perf_counter() - began) * 1000
            )
        idle, self._idle = self._idle, None
        if idle is not None:
            if idle.key == key and idle.open:
                debug("tts.socket reused, idle {:.1f}s", time.monotonic() - idle.since)
                return idle, True
            await _close(idle)
        return await _open(key, headers), False

    async def give_back(self, conn: _Conn) -> None:
        """Keep ``conn`` for the next turn, or close it when an open one is kept or it shut.

        Notes
        -----
        A kept socket Fish closed while it sat idle is replaced, so a warm-up after Fish
        dropped one still leaves an open socket for the next turn.
        """
        if not conn.open:
            await _close(conn)
            return
        stale = self._idle
        if stale is not None and stale.open:
            await _close(conn)
            return
        conn.since = time.monotonic()
        self._idle = conn
        if stale is not None:
            await _close(stale)

    async def aclose(self) -> None:
        """Stop a socket still opening, and close the idle one, if any."""
        warming, self._warming = self._warming, None
        try:
            if warming is not None and not warming.done():
                warming.cancel()
                await reap(warming)
        finally:
            # A cancelled caller still leaves no idle socket open behind it.
            idle, self._idle = self._idle, None
            if idle is not None:
                await _close(idle)


def socket_key(base_url: str, api_key: str, model: str) -> _Key | None:
    """Return what a socket for this Fish origin, key and model is opened with.

    Parameters
    ----------
    base_url : str
        Fish origin.
    api_key : str
        Fish key.
    model : str
        Fish TTS model, as sent in the ``model`` header.

    Returns
    -------
    _Key or None
        None when the key is empty or cannot go in a header.
    """
    token = api_key.strip()
    if not token or not is_header_safe(token):
        return None
    return _Key(_ws_url(base_url), token, model)


async def _open(key: _Key, headers: Mapping[str, str]) -> _Conn:
    """Open a socket, raising what the SDK raises when Fish refuses it."""
    upgrade = {**headers, "Authorization": f"Bearer {key.token}", "model": key.model}
    began = time.perf_counter()
    try:
        ws = await connect(
            key.url,
            ssl=tls_context() if key.url.startswith("wss:") else None,
            additional_headers=upgrade,
            open_timeout=_OPEN_TIMEOUT_S,
            close_timeout=_CLOSE_TIMEOUT_S,
            max_size=_MAX_MESSAGE_BYTES,
        )
    except InvalidStatus as exc:
        response = exc.response
        # The status decides the retry and whether the key is at fault; Retry-After rides
        # along in the headers. The body can name internals, so the reason phrase is kept.
        # Built from every raw item: a repeated header (two Set-Cookie) cannot go through dict().
        headers = httpx.Headers(list(response.headers.raw_items()))
        raise APIError(response.status_code, response.reason_phrase, headers=headers) from exc
    except (OSError, TimeoutError) as exc:
        raise WebSocketError(f"could not reach Fish: {exc}") from exc
    debug("tts.socket opened in {:.0f}ms", (time.perf_counter() - began) * 1000)
    return _Conn(key, ws)


def _pack(event: Any) -> bytes:
    if isinstance(event, str):
        event = TextEvent(text=event)
    return ormsgpack.packb(event.model_dump())


class LiveSocket:
    """One turn's ``FishSocket`` over a ``FishLink``'s socket.

    Parameters
    ----------
    headers : dict of str to str
        Sent on the upgrade when this turn opens a socket, such as its trace headers. A
        reused socket keeps the headers it was opened with.
    link : FishLink or None, optional
        Where the idle socket is kept. None opens a socket for this turn alone, closed at
        its end.
    """

    def __init__(self, headers: dict[str, str], link: FishLink | None = None) -> None:
        self.headers = headers
        self.link = link
        self._conn: _Conn | None = None

    def stream(self, events: AsyncIterator[Any], spec: TurnSpec) -> AsyncIterator[bytes]:
        """Run one session on the link's socket. See ``FishSocket.stream``.

        Parameters
        ----------
        events : AsyncIterator
            Text and flush events for this attempt.
        spec : TurnSpec
            Voice, model, format and key.

        Returns
        -------
        AsyncIterator
            Audio chunks, ending at Fish's ``finish``.

        Raises
        ------
        AuthenticationError
            The key is empty or holds a character a header cannot carry.
        """
        # A newline in the key would make the upgrade fail before Fish could answer, so
        # every later turn would fail the same way instead of stopping on 401.
        key = socket_key(spec.base_url, spec.api_key, spec.model)
        if key is None:
            raise AuthenticationError(401, "Invalid Token")
        return self._session(events, key, start_request(spec))

    async def _session(
        self, events: AsyncIterator[Any], key: _Key, start: dict[str, Any]
    ) -> AsyncIterator[bytes]:
        link = self.link or FishLink()
        conn, reused = await link.take(key, self.headers)
        self._conn = conn
        # The text is read once, by one task, whatever happens to the socket: cancelling a
        # read of the LLM stream would end that stream.
        frames: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
        feeder = asyncio.ensure_future(_feed(events, frames))
        outbox = _Outbox()
        heard = False
        try:
            while True:
                writer = asyncio.ensure_future(_write(conn, start, outbox, frames))
                try:
                    async for chunk in _receive(conn, writer):
                        # Only audio rules out sending the text again: it may have played.
                        heard = True
                        yield chunk
                    break
                except WebSocketError:
                    # A kept socket Fish closed while it sat idle fails before any reply.
                    # Nothing was played, so the same text goes again on a new socket.
                    if not reused or heard or conn.open:
                        raise
                    debug("tts.socket the reused one had closed, opening another")
                    await _close(conn)
                    conn = await _open(key, self.headers)
                    self._conn = conn
                    reused = False
                finally:
                    await _stop(writer)
        finally:
            await _stop(feeder)
        # Fish finished the session, so the socket can carry the next one.
        self._conn = None
        if self.link is None:
            await _close(conn)
        else:
            await link.give_back(conn)

    async def close(self) -> None:
        """Close the socket of a session that did not finish. Safe to call more than once."""
        conn, self._conn = self._conn, None
        if conn is not None:
            await _close(conn)


async def _stop(task: asyncio.Future[None]) -> None:
    if not task.done():
        task.cancel()
    await reap(task)


async def _feed(
    events: AsyncIterator[Any], frames: asyncio.Queue[bytes | BaseException | None]
) -> None:
    """Pack each text and flush event into ``frames``, then None, or the source's error."""
    try:
        async for event in events:
            if isinstance(event, (str, TextEvent, FlushEvent)):
                await frames.put(_pack(event))
    except asyncio.CancelledError:
        raise
    except (Exception, BaseExceptionGroup) as exc:  # noqa: BLE001 - raised by the reader
        await frames.put(exc)
    else:
        await frames.put(None)


async def _write(
    conn: _Conn,
    start: dict[str, Any],
    outbox: _Outbox,
    frames: asyncio.Queue[bytes | BaseException | None],
) -> None:
    """Start a session on ``conn``, resend what ``outbox`` holds, then the rest and the stop."""
    try:
        await conn.ws.send(ormsgpack.packb(start))
        for frame in outbox.sent:
            await conn.ws.send(frame)
        while not outbox.ended:
            item = await frames.get()
            if item is None:
                outbox.ended = True
                break
            if isinstance(item, BaseException):
                raise item
            outbox.sent.append(item)
            await conn.ws.send(item)
        await conn.ws.send(ormsgpack.packb(CloseEvent().model_dump()))
    except ConnectionClosed as exc:
        raise WebSocketError(_DROPPED) from exc


def _drop_recv(recv: asyncio.Future[Any]) -> None:
    """Stop a pending read, or take the error of one that ended as the turn was cut."""
    if not recv.done():
        # Cancelling a websockets recv() loses no data.
        recv.cancel()
    elif not recv.cancelled():
        # The socket closed as the turn was cut: its error is expected. Reading it keeps
        # asyncio from reporting it as never retrieved.
        recv.exception()


# A wait for Fish's next chunk this long outlasts the audio buffered ahead of it.
_LONG_WAIT_MS: Final = 1000.0


@dataclass(slots=True)
class _ChunkGaps:
    """How evenly Fish's audio came: chunks, bytes, and the longest wait for one.

    Only time spent waiting on the socket counts. Time the reader spent away, playing
    the last chunk, is not Fish being late.
    """

    chunks: int = 0
    total_bytes: int = 0
    longest_ms: float = 0.0
    long_waits: int = 0  # over _LONG_WAIT_MS, each one heard as a pause
    waited_ms: float = 0.0  # since the last chunk

    def waited(self, since: float) -> None:
        self.waited_ms += (time.perf_counter() - since) * 1000

    stalled: bool = False

    def stall_check_s(self) -> float | None:
        """How long to wait before saying Fish has stalled, or None when not watching."""
        if self.chunks == 0 or self.stalled:  # before the first chunk is time to first audio
            return None
        return max(0.0, (_LONG_WAIT_MS - self.waited_ms) / 1000)

    def stall_started(self) -> None:
        self.stalled = True
        debug(
            "tts.stall started: no audio from Fish for {:.0f}ms after {} chunks",
            self.waited_ms,
            self.chunks,
        )

    def note(self, size: int) -> float:
        gap_ms, self.waited_ms = self.waited_ms, 0.0
        if self.stalled:
            self.stalled = False
            debug("tts.stall ended after {:.0f}ms", gap_ms)
        self.chunks += 1
        self.total_bytes += size
        if self.chunks > 1:  # the first one's wait is Fish's time to first audio
            self.longest_ms = max(self.longest_ms, gap_ms)
            self.long_waits += gap_ms >= _LONG_WAIT_MS
        return gap_ms

    def brief(self) -> str:
        return (
            f"chunks={self.chunks} audio={self.total_bytes // 1000} kB"
            f" longest_wait={self.longest_ms:.0f}ms long_waits={self.long_waits}"
        )


async def _first_done(
    waits: set[asyncio.Future[Any]], gaps: _ChunkGaps
) -> set[asyncio.Future[Any]]:
    """Wait for the first of ``waits``, timing the wait and saying when Fish stalls."""
    while True:
        asked = time.perf_counter()
        done, _ = await asyncio.wait(
            waits, return_when=asyncio.FIRST_COMPLETED, timeout=gaps.stall_check_s()
        )
        gaps.waited(asked)
        if done:
            return done
        gaps.stall_started()  # Fish has gone quiet mid-reply for _LONG_WAIT_MS


async def _receive(conn: _Conn, sender: asyncio.Future[None]) -> AsyncIterator[bytes]:
    """Yield audio until ``finish``."""
    recv: asyncio.Future[Any] | None = None
    gaps = _ChunkGaps()
    try:
        while True:
            # Read before waiting: the sender may have failed while the caller held a chunk,
            # and a failed sender never sent the stop, so Fish would never finish.
            failed = sender.exception() if sender.done() and not sender.cancelled() else None
            if failed is not None:
                # The text source failed (the LLM stream, say), or a send found the socket
                # closed. Its own error goes up.
                raise failed
            if recv is None:
                recv = asyncio.ensure_future(conn.ws.recv())
            waits: set[asyncio.Future[Any]] = {recv} if sender.done() else {recv, sender}
            done = await _first_done(waits, gaps)
            if recv not in done:
                continue
            try:
                frame = recv.result()
            except ConnectionClosed as exc:
                raise WebSocketError(_DROPPED) from exc
            finally:
                recv = None
            if not isinstance(frame, bytes):
                continue
            message = ormsgpack.unpackb(frame)
            if not isinstance(message, dict):
                continue
            event = message.get("event")
            if event == "audio":
                if isinstance(audio := message.get("audio"), bytes) and audio:
                    gap_ms = gaps.note(len(audio))
                    trace("tts.audio {} bytes, waited {:.0f}ms for it", len(audio), gap_ms)
                    yield audio
                continue
            if event == "finish":
                debug("tts.finish reason={} {}", message.get("reason"), gaps.brief())
                if message.get("reason") == "error":
                    raise WebSocketError(_FINISH_ERROR)
                return
            # Anything else Fish sends is logged, with any bytes as their length.
            debug("fish.ws {}", ws_event_view(message))
            if event == "error":
                raise _error_event(message)
    finally:
        if recv is not None:
            _drop_recv(recv)


def _error_event(message: dict[Any, Any]) -> WebSocketError:
    """Return the error for Fish's ``error`` event, a busy error when it names the ceiling."""
    text = _ERROR_EVENT.format(message.get("error"))
    if message.get("max_concurrency") is not None:
        return FishBusyError(text)
    return WebSocketError(text)
