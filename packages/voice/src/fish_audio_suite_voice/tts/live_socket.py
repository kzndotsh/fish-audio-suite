"""Fish's realtime TTS websocket, kept open between turns.

Fish keeps the socket open after a session ends with ``finish`` (reason ``stop``), and the
next session on it starts sooner: on 2026-12-03, ``drama-3`` gave its first audio about
300 ms sooner from the first text, and about 575 ms sooner counting the connect. A
``FishLink`` holds that one idle socket for a speaker. ``LiveSocket`` runs one attempt of
one turn on it and gives it back only after a clean finish. A barge-in, an error, or any
session that did not finish closes it, so a socket is never reused mid-session.

Fish can also close the socket in the middle of a session. Every such drop is logged with
how long the session ran, how long since the last text, and the close code Fish sent. Once
audio has played, ``LiveSocket`` opens a new socket and goes on from the first sentence the
audio had not reached, instead of losing the rest of the reply.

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
from fish_audio_suite_voice.logutil.debug import debug, trace, warn
from fish_audio_suite_voice.logutil.meta import ws_event_view
from fish_audio_suite_voice.session.cancel import reap
from fish_audio_suite_voice.tts.played_text import spoken_prefix, unspoken_text, whole_sentences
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
# How many times one turn opens a new socket after Fish dropped one mid-reply.
_MAX_RESUMES: Final = 2
# Pings still go out every 20 s (websockets' default), which keeps a NAT mapping alive, but a
# late pong no longer closes the socket. Fish does not answer pings while it generates or
# waits for text: websockets' 20 s pong timeout closed the socket 30 to 60 s into a long or
# paused reply, as "no close frame". The SDK raises its own timeout to 60 s for the same reason.
_PING_TIMEOUT_S: Final = None
# Audio last came this long ago, after the stop: Fish had voiced everything it was sent. Well
# past the 1 s waits Fish's audio often has mid-reply, as losing the tail is worse than a repeat.
_ALL_VOICED_S: Final = 5.0
# Nothing at all from Fish this long after the stop: the connection is dead. With no pong
# timeout, this is what ends a turn on a network that stopped answering.
_NO_REPLY_S: Final = 30.0


class _DroppedError(WebSocketError):
    """Fish's socket closed in the middle of a session, before its ``finish``.

    Worded as the SDK words a dropped socket, followed by what the session had done: how
    long it ran, how long since its last text, the audio it sent, and the close code.
    """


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


@dataclass(frozen=True, slots=True)
class _Frame:
    """One packed text or flush event, and the text it carries ("" for a flush)."""

    data: bytes
    text: str = ""


@dataclass(slots=True)
class _Outbox:
    """What this session has sent and received, for a resend and for the drop's log line.

    Attributes
    ----------
    sent : list of _Frame
        Frames sent on this session, sent again first if it starts over.
    ended : bool
        Whether the text source has ended.
    stopped_at : float or None
        When the stop went on this session.
    started : float or None
        When the start event went, on the monotonic clock.
    last_text : float or None
        When the last text frame went.
    audio_bytes : int
        Audio Fish sent on this session.
    """

    sent: list[_Frame] = field(default_factory=list[_Frame])
    ended: bool = False
    stopped_at: float | None = None
    started: float | None = None
    last_text: float | None = None
    last_audio: float | None = None
    audio_bytes: int = 0

    def text(self) -> str:
        """Return the text sent on this session."""
        return "".join(frame.text for frame in self.sent)

    def voiced_all(self) -> bool:
        """Whether Fish's audio came after the last text and then stopped for a while.

        Once the stop was sent, that means every word was voiced and heard, so the rate
        estimate, which can fall short on a long reply, is not used.
        """
        if self.last_audio is None or self.last_text is None or self.last_audio < self.last_text:
            return False
        return time.monotonic() - self.last_audio >= _ALL_VOICED_S

    def resume_with(self, rest: str) -> None:
        """Start a new session that first sends ``rest``, then the text still to come."""
        self.sent = [_Frame(_pack(rest), rest), _Frame(_pack(FlushEvent()))] if rest else []
        self.started = self.last_text = self.last_audio = None
        self.stopped_at = None
        self.audio_bytes = 0

    def dropped(self, closed: ConnectionClosed) -> _DroppedError:
        """Return the error for a socket that closed mid-session, with what the session did."""
        now = time.monotonic()
        return self._error(_close_detail(closed), now)

    def silent(self) -> _DroppedError:
        """Return the error for a socket that sent nothing for ``_NO_REPLY_S`` after the stop."""
        return self._error(
            f"nothing from Fish for {_NO_REPLY_S:.0f}s after the stop", time.monotonic()
        )

    def _error(self, detail: str, now: float) -> _DroppedError:
        parts = [detail]
        if self.started is not None:
            parts.append(f"after {now - self.started:.1f}s")
        if self.last_text is not None:
            parts.append(f"{now - self.last_text:.1f}s after the last text")
        parts.append(f"{self.audio_bytes // 1000} kB of audio")
        return _DroppedError(f"{_DROPPED} ({', '.join(parts)})")


def _close_detail(closed: ConnectionClosed) -> str:
    """Say how the socket closed: Fish's close code and reason, or ours, or that none came."""
    frame = closed.rcvd
    if frame is not None:
        reason = f" {frame.reason!r}" if frame.reason else ""
        return f"close code {frame.code}{reason}"
    ours = closed.sent
    if ours is not None:  # this side closed it, such as on a keepalive timeout
        reason = f" {ours.reason!r}" if ours.reason else ""
        return f"no close frame, closed here with code {ours.code}{reason}"
    return "no close frame"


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
            ping_timeout=_PING_TIMEOUT_S,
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
        self._closing = False  # close() was called: a drop now is the turn's own doing
        self._resumes = 0
        # Audio of words a resume played a second time, left out of what the turn heard.
        self.repeated_bytes: int = 0
        self._replay_owed = 0  # of the words a resume will say again, not yet played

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
        self._closing = False  # a retry of the turn after an earlier close
        return self._session(events, key, spec)

    def _resume_text(self, exc: WebSocketError, spec: TurnSpec, outbox: _Outbox) -> str | None:
        """Return the text a new socket starts with after a drop, or None to give up.

        Fish's audio so far has all reached the player, so it is all heard. The rest starts
        at the first sentence that audio had not finished. Only PCM can be measured that way.
        A drop the turn caused itself (a barge-in closes the socket) is never resumed.
        """
        if not isinstance(exc, _DroppedError) or self._closing or self._resumes >= _MAX_RESUMES:
            return None
        if spec.audio_format != "pcm":
            return None
        if outbox.stopped_at is not None and outbox.voiced_all():
            # The stop was sent and every word was voiced: only Fish's finish was lost. Before
            # the stop, Fish may still hold a last sentence that had no flush, so not then.
            debug("tts.resume everything sent was voiced")
            return None
        sent = outbox.text()
        heard = spoken_prefix(
            sent,
            bytes_played=outbox.audio_bytes,
            sample_rate=spec.sample_rate,
            audio_format=spec.audio_format,
            got_audio=outbox.audio_bytes > 0,
            cancelled=False,
            failed=True,
            speed=spec.speed,
        )
        if outbox.ended and not unspoken_text(sent, heard, min_chars=1):
            return None  # every word was spoken: only Fish's finish was lost
        whole = whole_sentences(heard)
        # Every unheard word goes again, however short: this is the end of the reply.
        rest = unspoken_text(sent, whole, min_chars=1)
        # The words after the last whole sentence are played twice. The turn's count of
        # what was heard must not move on for the second time.
        # Counted only as the new socket's audio arrives, so a resume that never plays
        # anything takes nothing off what was heard.
        if heard:
            self._replay_owed += outbox.audio_bytes * (len(heard) - len(whole)) // len(heard)
        debug(
            "tts.resume {} of {} chars heard, {} chars to send again",
            len(heard),
            len(sent),
            len(rest),
        )
        return rest

    async def _session(
        self, events: AsyncIterator[Any], key: _Key, spec: TurnSpec
    ) -> AsyncIterator[bytes]:
        start = start_request(spec)
        link = self.link or FishLink()
        conn, reused = await link.take(key, self.headers)
        self._conn = conn
        # The text is read once, by one task, whatever happens to the socket: cancelling a
        # read of the LLM stream would end that stream.
        frames: asyncio.Queue[_Frame | BaseException | None] = asyncio.Queue()
        feeder = asyncio.ensure_future(_feed(events, frames))
        outbox = _Outbox()
        heard = False
        try:
            while True:
                writer = asyncio.ensure_future(_write(conn, start, outbox, frames))
                try:
                    async for chunk in _receive(conn, writer, outbox):
                        # Only audio rules out sending the text again: it may have played.
                        heard = True
                        outbox.audio_bytes += len(chunk)
                        outbox.last_audio = time.monotonic()
                        replayed = min(self._replay_owed, len(chunk))
                        self._replay_owed -= replayed
                        self.repeated_bytes += replayed
                        yield chunk
                    break
                except WebSocketError as exc:
                    await _stop(writer)
                    if reused and not heard and not conn.open:
                        # A kept socket Fish closed while it sat idle fails before any reply.
                        # Nothing was played, so the same text goes again on a new socket.
                        debug("tts.socket the reused one had closed, opening another")
                    elif heard and (rest := self._resume_text(exc, spec, outbox)) is not None:
                        self._resumes += 1
                        warn(f"[tts] {exc}; reconnecting to finish the reply")
                        outbox.resume_with(rest)
                    else:
                        raise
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
        self._closing = True
        conn, self._conn = self._conn, None
        if conn is not None:
            await _close(conn)


async def _stop(task: asyncio.Future[None]) -> None:
    if not task.done():
        task.cancel()
    await reap(task)


async def _feed(
    events: AsyncIterator[Any], frames: asyncio.Queue[_Frame | BaseException | None]
) -> None:
    """Pack each text and flush event into ``frames``, then None, or the source's error."""
    try:
        async for event in events:
            if isinstance(event, (str, TextEvent, FlushEvent)):
                text = event if isinstance(event, str) else getattr(event, "text", "")
                await frames.put(_Frame(_pack(event), text))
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
    frames: asyncio.Queue[_Frame | BaseException | None],
) -> None:
    """Start a session on ``conn``, resend what ``outbox`` holds, then the rest and the stop."""
    try:
        await conn.ws.send(ormsgpack.packb(start))
        outbox.started = time.monotonic()
        for frame in outbox.sent:
            await conn.ws.send(frame.data)
            if frame.text:  # a resume's text: the clock for voiced_all starts here too
                outbox.last_text = time.monotonic()
        while not outbox.ended:
            item = await frames.get()
            if item is None:
                outbox.ended = True
                break
            if isinstance(item, BaseException):
                raise item
            outbox.sent.append(item)
            await conn.ws.send(item.data)
            if item.text:
                outbox.last_text = time.monotonic()
        await conn.ws.send(ormsgpack.packb(CloseEvent().model_dump()))
        outbox.stopped_at = time.monotonic()
    except ConnectionClosed as exc:
        raise outbox.dropped(exc) from exc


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
    waits: set[asyncio.Future[Any]], gaps: _ChunkGaps, outbox: _Outbox, heard_at: float
) -> set[asyncio.Future[Any]]:
    """Wait for the first of ``waits``, timing the wait and saying when Fish stalls.

    Raises the session's drop error once Fish has sent nothing for ``_NO_REPLY_S`` since
    the stop and since ``heard_at``, its last message.
    """
    while True:
        stall = gaps.stall_check_s()
        left = None
        if outbox.stopped_at is not None:
            left = max(outbox.stopped_at, heard_at) + _NO_REPLY_S - time.monotonic()
            if left <= 0:
                raise outbox.silent()
        timeout = left if stall is None else stall if left is None else min(stall, left)
        asked = time.perf_counter()
        done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED, timeout=timeout)
        gaps.waited(asked)
        if done:
            return done
        if stall is not None and timeout == stall:
            gaps.stall_started()  # Fish has gone quiet mid-reply for _LONG_WAIT_MS


async def _receive(
    conn: _Conn, sender: asyncio.Future[None], outbox: _Outbox
) -> AsyncIterator[bytes]:
    """Yield audio until ``finish``."""
    recv: asyncio.Future[Any] | None = None
    gaps = _ChunkGaps()
    heard_at = time.monotonic()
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
            done = await _first_done(waits, gaps, outbox, heard_at)
            if recv not in done:
                continue
            try:
                frame = recv.result()
            except ConnectionClosed as exc:
                raise outbox.dropped(exc) from exc
            finally:
                recv = None
            heard_at = time.monotonic()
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
