"""The daemon's behaviour with no HTTP in it: speak, listen, converse, mute, floor and arming."""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from typing import Any, Final, Literal

from fish_audio_suite_daemon._version import read_build, read_version
from fish_audio_suite_daemon.config import DaemonConfig
from fish_audio_suite_daemon.earcons import EARCONS, SAMPLE_RATE, render
from fish_audio_suite_daemon.engine_port import EnginePort
from fish_audio_suite_daemon.holding import HoldingTimer, PhrasePicker, describe
from fish_audio_suite_daemon.hub import EventHub
from fish_audio_suite_daemon.protocol import LISTEN_MODES, PROTOCOL, DaemonState
from fish_audio_suite_daemon.spoken_forms import SpokenStream, spoken_form
from fish_audio_suite_kit import is_backchannel
from fish_audio_suite_voice import (
    CallHandle,
    PortAudioMissingError,
    RecognitionError,
    SpeakResult,
)
from fish_audio_suite_voice.session.events import Dropped, Event, Interim, Listening, Speaking
from fish_audio_suite_voice.tts.played_text import unspoken_text

__all__ = ["DaemonService", "ServiceError"]

_log = logging.getLogger(__name__)

LISTEN_SLICE_S: Final = 1.0
"""How long a background listen waits for speech before it checks for a stop, mute or speak."""
_RETRY_S: Final = 1.0
"""The always-on loop's first wait after a failure worth another listen; it doubles from there."""
_MAX_RETRY_S: Final = 30.0
"""The longest the always-on loop waits between attempts while recognition keeps failing."""
_HANDOFF_S: Final = 0.05
"""How often a call that needs the background listen to end repeats ``engine.stop``."""
_MAX_SESSION_CHARS: Final = 200
_MAX_SPOKE: Final = 1000
"""How many sessions ``speak(final=True)`` remembers as having spoken, before it forgets all."""

STREAM_IDLE_S: Final = 60.0
MAX_RESUMES: Final = 2  # times one streamed reply resumes after a barge-in with no words
"""How long a speech stream waits for its next piece before it ends, so a client that died
without closing its stream cannot hold the speaker."""
BARGE_LISTEN_S: Final = 15.0
"""How long the daemon waits for the end of the words that cut a streamed speech off."""
_MAX_STREAMS: Final = 8
_REMEMBERED_STREAMS: Final = 64
"""How many ended streams are remembered, so late pieces of one are dropped, not re-opened."""
_MAX_STREAM_ID: Final = 200
MOD_TTL_S: Final = 120.0
MAX_ALIASES: Final = 8  # later ids one mod's conversation is known by
"""How long a mod counts as attached after it last said so. It repeats the call as it polls."""
SPEAK_MODES: Final = ("all", "final", "off")
HOLDING_TICK_S: Final = 0.25
"""How often the daemon checks whether a holding phrase is due."""

type Result = dict[str, Any]


class ServiceError(Exception):
    """A request the daemon refuses or cannot finish, with the HTTP status it maps to.

    Parameters
    ----------
    status : int
        The HTTP status.
    code : str
        A short machine-readable name, such as ``recognition_failed``.
    message : str
        What went wrong, fit to show the user.
    fatal : bool, optional
        True when trying again will fail the same way until something is fixed (Fish refused
        the API key).

    Attributes
    ----------
    status : int
        As the parameter.
    code : str
        As the parameter.
    fatal : bool
        As the parameter.
    """

    def __init__(self, status: int, code: str, message: str, *, fatal: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.fatal = fatal


def _speak_dict(result: SpeakResult) -> Result:
    return {
        "completed": result.completed,
        "heard": result.heard,
        "interrupted_by": result.interrupted_by,
        "error": result.error,
    }


class _Stream:
    """A reply being spoken as it arrives: the pieces the client sent and the flags that end it."""

    def __init__(self, idle_s: float) -> None:
        self.pieces: queue.Queue[str | None] = queue.Queue()
        self.cancelled = threading.Event()
        self.finished = False  # the client said no more pieces are coming
        self.sent: list[str] = []  # the pieces handed to the engine, to resume a cut reply
        self.drained = False  # the end marker was read: a second pass has nothing to wait for
        self._idle_s = idle_s
        self._spoken = SpokenStream()

    def finish(self) -> None:
        """Say no more pieces are coming. What was sent is still spoken."""
        self.finished = True
        self.pieces.put(None)

    def cancel(self) -> None:
        """End the stream now, dropping what has not been taken."""
        self.cancelled.set()
        self.pieces.put(None)

    def __iter__(self) -> Iterator[str]:
        # Pieces are said as a person reads code aloud. A piece can end halfway through a
        # path, so the words are held until the token ends, and the rest when the stream does.
        while not (self.cancelled.is_set() or self.drained):
            try:
                piece = self.pieces.get(timeout=self._idle_s)
            except queue.Empty:
                break
            if piece is None:
                self.drained = True
                break
            said = self._spoken.feed(piece)
            if said:
                self.sent.append(said)
                yield said
        rest = self._spoken.finish()
        if rest and not self.cancelled.is_set():
            self.sent.append(rest)
            yield rest


@dataclass(eq=False, slots=True)
class _Call:
    """One foreground call or background listen: whose it is, and what it is doing now.

    The handle is passed to every engine call the request makes (a converse's speech and its
    listen, a stream's speech and the listen for the words that cut it off), so stopping it
    ends the whole request and nothing else.
    """

    handle: CallHandle
    session: str | None
    phase: Literal["idle", "speak", "listen"] = "idle"
    background: bool = False


class _Worker:
    """The background listen of ``arm``: a thread and the flag that ends it."""

    def __init__(self, *, one_shot: bool, deadline: float | None) -> None:
        self.one_shot = one_shot
        self.deadline = deadline
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None


class DaemonService:
    """Owns one engine and everything the API does with it.

    Parameters
    ----------
    engine : EnginePort
        The voice engine, or a stand-in.
    config : DaemonConfig
        The daemon settings.
    hub : EventHub or None, optional
        Where events go. A new hub when None.
    clock : Callable, optional
        Monotonic seconds. Tests pass their own.
    stream_idle_s : float, optional
        How long a speech stream waits for its next piece before it ends.
    holding : HoldingTimer or None, optional
        When holding phrases are due. Tests pass one with short waits.
    holding_tick_s : float, optional
        How often the daemon checks whether a holding phrase is due.

    Notes
    -----
    Foreground calls (``speak``, ``listen``, ``converse``) pause the background listen for as
    long as they run, so a reply is never taken by the always-on loop. Whichever session made
    the last foreground call, or claimed ``floor``, holds the floor, and an utterance heard
    in the background is addressed to it. ``mute`` stops listening, not speaking.
    """

    def __init__(
        self,
        engine: EnginePort,
        config: DaemonConfig,
        *,
        hub: EventHub | None = None,
        clock: Callable[[], float] = time.monotonic,
        stream_idle_s: float = STREAM_IDLE_S,
        holding: HoldingTimer | None = None,
        holding_tick_s: float = HOLDING_TICK_S,
    ) -> None:
        self.hub: EventHub = hub or EventHub()
        self._stream_idle_s = stream_idle_s
        self.shutdown_requested: threading.Event = threading.Event()
        self._engine = engine
        self._config = config
        self._clock = clock
        self._cond = threading.Condition()
        self._muted = False
        self._floor: str | None = None
        self._spoke: set[str] = set()  # sessions that spoke since their last final speech
        self._streams: dict[tuple[str, str], _Stream] = {}
        self._ended: deque[tuple[str, str]] = deque(maxlen=_REMEMBERED_STREAMS)
        self._mods: dict[str, tuple[str, float]] = {}  # session -> speak mode, expiry
        self._aliases: dict[str, str] = {}  # a later id of a mod's conversation -> the mod's
        self._stream_tickets = 0  # handed to streams as they open
        self._stream_turn = 0  # the ticket of the stream that may speak now
        self._forfeited: set[int] = set()  # tickets of streams that never started
        self._foreground = 0
        self._calls: set[_Call] = set()  # every foreground call and background listen running
        self._worker_listening = False
        self._worker: _Worker | None = None
        self._last_state: DaemonState | None = None
        self._last_activity = clock()
        self._holding = holding or HoldingTimer.from_env()
        self._picker = PhrasePicker()
        self._holding_tick_s = holding_tick_s
        self._holding_thread: threading.Thread | None = None
        self._holding_call: _Call | None = None  # the phrase being said, so an end can stop it
        self._closed = threading.Event()
        self._unsubscribe = engine.subscribe(self._on_engine_event)
        self._build = read_build()  # now, before the files on disk can change under us

    # -- reading -------------------------------------------------------------------------

    @property
    def state(self) -> DaemonState:
        """What the daemon is doing: the engine's state, or ``muted`` when it is idle and muted."""
        engine = self._engine.state
        if engine != "idle":
            return engine
        return "muted" if self._muted else "idle"

    def status(self) -> Result:
        """Describe the daemon.

        Returns
        -------
        dict
            ``state``, ``listen_mode``, ``armed``, ``muted``, ``voice_id``, ``floor``, ``mods``
            (the sessions with a hands-free mod attached), ``protocol``, ``version``, ``build``
            (``read_build`` as the daemon started, which ``start`` compares to replace a daemon
            running old code) and ``pid``.
        """
        with self._cond:
            armed = self._worker is not None
            floor = self._floor
            muted = self._muted
            mods = self._live_mods()
        return {
            "state": self.state,
            "listen_mode": self._config.listen_mode,
            "armed": armed,
            "muted": muted,
            "voice_id": self._engine.voice_id,
            "floor": floor,
            "mods": mods,
            "protocol": PROTOCOL,
            "version": read_version(),
            "build": self._build,
            "pid": os.getpid(),
        }

    # -- engine events and state ---------------------------------------------------------

    def _refresh_state(self) -> None:
        with self._cond:
            state = self.state
            if state == self._last_state:
                return
            self._last_state = state
            self.hub.publish("state", state=state)

    def _on_engine_event(self, event: Event) -> None:
        if isinstance(event, Speaking | Interim):
            with self._cond:
                self._holding.heard(self._clock())
        if isinstance(event, Listening):
            self._refresh_state()
            self.hub.publish("listening")
        elif isinstance(event, Speaking):
            self._refresh_state()
            self.hub.publish("speaking")
        elif isinstance(event, Interim):
            self.hub.publish("interim", text=event.text)
        elif isinstance(event, Dropped):
            self.hub.publish("dropped", reason=event.reason, chars=event.chars)

    # -- activity and idle exit ----------------------------------------------------------

    def touch(self) -> None:
        """Note that a request came in, which postpones the idle exit."""
        self._last_activity = self._clock()

    def idle_expired(self) -> bool:
        """Say whether the daemon has been unused for ``idle_exit_s``.

        Returns
        -------
        bool
            True when ``idle_exit_s`` is set, nothing is armed, running or subscribed, and no
            request has come in for that long.
        """
        limit = self._config.idle_exit_s
        if limit <= 0:
            return False
        with self._cond:
            busy = self._worker is not None or self._foreground > 0
        if busy or self.hub.clients > 0 or self._engine.state != "idle":
            return False
        return self._clock() - self._last_activity >= limit

    # -- the floor -----------------------------------------------------------------------

    def _claim(self, session: str | None) -> None:
        if session is None:
            return
        with self._cond:
            if session == self._floor:
                return
            self._floor = session
        self.hub.publish("floor", session=session)

    def claim_floor(self, session: str) -> Result:
        """Make ``session`` the one that always-on utterances are addressed to.

        Parameters
        ----------
        session : str
            The claimant. Any non-blank name up to 200 characters.

        Returns
        -------
        dict
            ``floor``, the new holder.

        Raises
        ------
        ServiceError
            400 when the name is blank or too long.
        """
        self._claim(self._session(session))
        return {"floor": session.strip()}

    @staticmethod
    def _session(session: str | None) -> str | None:
        if session is None:
            return None
        cleaned = session.strip()
        if not cleaned or len(cleaned) > _MAX_SESSION_CHARS:
            raise ServiceError(400, "bad_request", "session must be 1 to 200 characters")
        return cleaned

    # -- foreground calls ----------------------------------------------------------------

    @contextlib.contextmanager
    def _foreground_call(self, session: str | None, *, claim: bool = True) -> Generator[_Call]:
        """Run a call with the mic to itself, and yield it.

        The call's ``session`` is whom its events name: the calling session, or the floor
        holder when the call named none. A stop for that session ends the call. With ``claim``
        False the session does not take the floor (a holding phrase is not the user talking to
        that session).
        """
        cleaned = self._session(session)
        if claim:
            self._claim(cleaned)
        with self._cond:
            self._foreground += 1
            call = _Call(CallHandle(), cleaned if cleaned is not None else self._floor)
            self._calls.add(call)
        try:
            self._end_worker_listen(lambda: True)
            yield call
        finally:
            # Ends nothing that is running: it releases the engine a barge-in kept for a
            # listen that never came (muted, or the request ended first).
            self._engine.stop(call=call.handle)
            with self._cond:
                self._foreground -= 1
                self._calls.discard(call)
                self._cond.notify_all()
            self._refresh_state()

    def _stop_calls(self, match: Callable[[_Call], bool]) -> None:
        """End the engine calls of every running call that ``match`` picks, and no others."""
        with self._cond:
            found = [c.handle for c in self._calls if match(c)]
        for handle in found:
            self._engine.stop(call=handle)

    def _end_worker_listen(self, waiting: Callable[[], bool]) -> None:
        """Stop the background listen's engine call, again and again, until it has returned.

        Only the background listen is stopped, never another session's speech or listen. A
        stopped handle stays stopped, so the stop cannot be lost to the engine not having
        registered the listen yet; ``waiting`` says whether to keep at it until it returns.
        """
        while waiting():
            with self._cond:
                if not self._worker_listening:
                    return
            self._stop_calls(lambda c: c.background)
            with self._cond:
                if self._worker_listening:
                    self._cond.wait(_HANDOFF_S)

    def _engine_failure(self, e: Exception) -> ServiceError:
        if isinstance(e, RecognitionError):
            code = "fish_key_rejected" if e.fatal else "recognition_failed"
            return ServiceError(502, code, str(e), fatal=e.fatal)
        if isinstance(e, PortAudioMissingError | OSError):
            return ServiceError(503, "audio_unavailable", str(e))
        if isinstance(e, RuntimeError):
            return ServiceError(503, "engine_closed", str(e))
        return ServiceError(400, "bad_request", str(e))

    def _speak(
        self, text: str | Iterable[str], call: _Call, *, then_listen: bool = False
    ) -> Result:
        session = call.session
        with self._cond:
            call.phase = "speak"
        try:
            if isinstance(text, str):  # a stream says its pieces this way as they arrive
                text = spoken_form(text)
            result = self._engine.speak(text, call=call.handle, then_listen=then_listen)
        except (OSError, RuntimeError, ValueError) as e:
            failure = self._engine_failure(e)
            self.hub.publish("error", code=failure.code, message=str(failure))
            raise failure from e
        done = _speak_dict(result)
        self.hub.publish("speak_done", session=session, **done)
        if result.interrupted_by == "barge_in":
            self.hub.publish("barge_in", heard=result.heard, session=session)
        return done

    def _listen(self, timeout_s: float | None, call: _Call) -> Result:
        with self._cond:
            if self._muted:
                return {"text": None, "muted": True}
            call.phase = "listen"
        try:
            said = self._engine.listen(timeout_s, call=call.handle)
        except (RecognitionError, OSError, RuntimeError, ValueError) as e:
            raise self._engine_failure(e) from e
        finally:
            with self._cond:
                call.phase = "idle"
        if said is None:
            return {"text": None}
        return {"text": said.text, "duration_s": said.duration_s}

    def _note_spoke(self, session: str | None) -> None:
        cleaned = self._session(session)
        if cleaned is None:
            return
        with self._cond:
            if len(self._spoke) >= _MAX_SPOKE:
                self._spoke.clear()
            self._spoke.add(cleaned)

    def _spoke_since_final(self, session: str | None) -> bool:
        cleaned = self._session(session)
        if cleaned is None:
            return False
        with self._cond:
            spoke = cleaned in self._spoke
            self._spoke.discard(cleaned)
        return spoke

    @staticmethod
    def _skipped(*, wait: bool) -> Result:
        if not wait:
            return {"accepted": True, "skipped": True}
        done = {"completed": True, "heard": "", "interrupted_by": None, "error": None}
        return {**done, "skipped": True}

    def _speak_noted(
        self,
        text: str | Iterable[str],
        call: _Call,
        session: str | None,
        *,
        then_listen: bool = False,
    ) -> Result:
        """Speak for a session noted as having spoken, and forget the note if nothing was heard.

        The note is taken before the speech starts, so a final speech that arrives while it
        plays is still skipped; a speech that fails or plays nothing does not count.
        """
        try:
            done = self._speak(text, call, then_listen=then_listen)
        except ServiceError:
            self._forget_spoke(session)
            raise
        if not done["heard"]:
            self._forget_spoke(session)
        return done

    def _forget_spoke(self, session: str | None) -> None:
        cleaned = self._session(session)
        if cleaned is None:
            return
        with self._cond:
            self._spoke.discard(cleaned)

    def speak(
        self,
        text: str,
        *,
        session: str | None = None,
        wait: bool = True,
        final: bool = False,
        unless_mod: bool = False,
    ) -> Result:
        """Speak, and wait or not.

        Parameters
        ----------
        text : str
            What to say.
        session : str or None, optional
            The calling session, which takes the floor.
        wait : bool, optional
            Return when the speech is over, with its result. When False, return at once and
            publish the result as a ``speak_done`` event.
        final : bool, optional
            The end-of-turn reading of a session's answer (the plugin's Stop hook). It is
            skipped when ``session`` spoke or conversed since its last final speech, since the
            user has already heard from it this turn, and when its hands-free mod speaks every
            reply as it is written.
        unless_mod : bool, optional
            Skip it when ``session`` has a hands-free mod attached that speaks every reply as it
            is written (the MCP ``speak`` tool sets this), so the same words are not said twice.

        Returns
        -------
        dict
            ``completed``, ``heard``, ``interrupted_by`` and ``error``; or ``accepted`` when
            ``wait`` is False. A skipped speech (``final`` or ``unless_mod``) also carries
            ``skipped``: True.

        Raises
        ------
        ServiceError
            400 for a blank text or session, 503 when audio is unavailable or the engine closed.
        """
        if not text.strip():
            raise ServiceError(400, "bad_request", "text must not be blank")
        if (final or unless_mod) and self._mod_speaks(session):
            if final:  # the turn is over: its note must not skip the next turn's final speech
                self._spoke_since_final(session)
            return self._skipped(wait=wait)
        if final and self._spoke_since_final(session):
            return self._skipped(wait=wait)
        if not final:
            self._note_spoke(session)

        def speak(text: str, call: _Call) -> Result:
            if final:
                return self._speak(text, call)
            return self._speak_noted(text, call, session)

        if wait:
            with self._foreground_call(session) as call:
                return speak(text, call)
        context = self._foreground_call(session)
        call = context.__enter__()

        def background() -> None:
            try:
                speak(text, call)
            except ServiceError as e:
                _log.warning("background speech failed: %s", e)
            finally:
                context.__exit__(None, None, None)

        threading.Thread(target=background, name="daemon-speak", daemon=True).start()
        return {"accepted": True}

    # -- streamed speech and hands-free mods ---------------------------------------------

    def speak_stream(
        self, *, session: str, stream: str, text: str = "", end: bool = False
    ) -> Result:
        """Speak a reply as it is written: open a stream, add to it, or close it.

        Parameters
        ----------
        session : str
            The session the text belongs to, which takes the floor.
        stream : str
            The stream's name, chosen by the client (1 to 200 characters), such as one
            model request of a turn. The first piece with a new name opens it.
        text : str, optional
            The next piece of text. The engine starts speaking after the first sentence.
        end : bool, optional
            No more pieces are coming: what was sent is spoken to the end, then it closes.

        Returns
        -------
        dict
            ``accepted``: True, and ``active``: False when the piece was dropped because the
            stream already ended (it was closed, finished, was stopped, or went idle), so the
            client can stop sending. The call never waits for the speech.

        Raises
        ------
        ServiceError
            400 for a blank session or stream name, 429 when too many streams are open.

        Notes
        -----
        The stream counts as the session speaking this turn, as ``speak`` does, once some of it
        was heard. A ``stop``
        ends every stream. A stream that gets no piece for ``STREAM_IDLE_S`` ends, so a client
        that died cannot keep the speaker.
        """
        cleaned = self._session(session)
        name = stream.strip()
        if cleaned is None or not name or len(name) > _MAX_STREAM_ID:
            raise ServiceError(400, "bad_request", "session and stream must be 1 to 200 characters")
        key = (cleaned, name)
        open_now: _Stream | None = None
        ticket = 0
        with self._cond:
            current = self._streams.get(key)
            if current is not None and (current.cancelled.is_set() or current.finished):
                # Stopped, or closed by the client, and not yet retired: a piece queued after
                # the end would never be read.
                return {"accepted": True, "active": False}
            if current is None:
                if key in self._ended or not text.strip():
                    return {"accepted": True, "active": False}
                if len(self._streams) >= _MAX_STREAMS:
                    raise ServiceError(429, "too_many_streams", "too many speech streams are open")
                current = open_now = _Stream(self._stream_idle_s)
                self._streams[key] = current
                ticket = self._stream_tickets
                self._stream_tickets += 1
            if text:
                current.pieces.put(text)
            if end:
                current.finish()
        if open_now is not None:
            self._stop_holding(cleaned)  # Claude speaks now: a holding phrase gives way
            self._note_spoke(cleaned)
            self._start_stream(key, open_now, ticket)
        return {"accepted": True, "active": True}

    def _start_stream(self, key: tuple[str, str], stream: _Stream, ticket: int) -> None:
        """Speak a stream on its own thread, after every stream opened before it.

        The engine's lock is not first come, first served, so streams take turns by ticket:
        the steps of a reply are said in order, and the listen for the words that cut one off
        runs before the next stream can speak. A different session's speech cannot come in
        between either: the speech asks the engine to keep its slot for that listen.
        """
        try:
            context = self._foreground_call(key[0])
            call = context.__enter__()
        except BaseException:
            self._forfeit(key, stream, ticket)
            raise

        def background() -> None:
            try:
                with self._cond:
                    while self._stream_turn != ticket:
                        self._cond.wait()
                if stream.cancelled.is_set():  # stopped while it waited its turn
                    return
                spoken = self._speak_noted(stream, call, key[0], then_listen=True)
                # A barge-in with no words in it (a key click, a cough, "mm-hmm") was a false
                # alarm: say the rest again and go on with the stream, which stays open meanwhile.
                resumes = 0
                while spoken["interrupted_by"] == "barge_in":
                    if self._hear_interruption(call) or stream.cancelled.is_set():
                        break
                    if resumes >= MAX_RESUMES:
                        # Cut off again and again with no words: likely the speaker's own
                        # echo, so the reply would only repeat in pieces. It ends here.
                        _log.info("barge-in had no words %d times; ending the reply", resumes + 1)
                        break
                    resumes += 1
                    rest = unspoken_text("".join(stream.sent), spoken["heard"])
                    stream.sent = [rest] if rest else []
                    _log.info("barge-in had no words; resuming the reply")
                    self.hub.publish("resumed", session=key[0])
                    spoken = self._speak_noted(
                        chain(stream.sent[:1], stream), call, key[0], then_listen=True
                    )
                self._retire(key, stream)
            except ServiceError as e:
                _log.warning("streamed speech failed: %s", e)
            finally:
                self._retire(key, stream)
                with self._cond:
                    self._pass_turn()
                context.__exit__(None, None, None)

        try:
            threading.Thread(target=background, name="daemon-speak-stream", daemon=True).start()
        except BaseException:
            context.__exit__(None, None, None)
            self._forfeit(key, stream, ticket)
            raise

    def _pass_turn(self) -> None:
        """Give the turn to the next stream that is still to speak. Holds ``_cond``."""
        self._stream_turn += 1
        while self._stream_turn in self._forfeited:
            self._forfeited.discard(self._stream_turn)
            self._stream_turn += 1
        self._cond.notify_all()

    def _forfeit(self, key: tuple[str, str], stream: _Stream, ticket: int) -> None:
        """Give up the turn of a stream that could not start, so later streams are not stuck."""
        self._retire(key, stream)
        with self._cond:
            if self._stream_turn == ticket:
                self._pass_turn()
            else:
                self._forfeited.add(ticket)

    def _retire(self, key: tuple[str, str], stream: _Stream) -> None:
        """Forget a stream that has ended, so late pieces of it are dropped, not re-opened."""
        stream.cancel()
        with self._cond:
            if self._streams.get(key) is stream:
                del self._streams[key]
            if key not in self._ended:
                self._ended.append(key)

    def _hear_interruption(self, call: _Call) -> bool:
        """Take the words that cut a streamed speech off, which nobody else is listening for.

        The engine keeps the speech that caused a barge-in for the next listen. A streamed
        reply has no converse call to listen next, so the daemon does and publishes an
        ``utterance`` event, marked ``barge_in``, for the session whose speech was cut off.
        The speech was started with ``then_listen`` and this listen shares its handle, so the
        engine is kept for it: another session's speech cannot come in between and drop the
        words.

        Returns
        -------
        bool
            True when words were heard and published. False for no words, a backchannel such
            as "mm-hmm", or a failed recognition: the caller then resumes the reply.
        """
        session = call.session
        try:
            heard = self._listen(BARGE_LISTEN_S, call)
        except ServiceError as e:
            _log.warning("could not hear the interruption: %s", e)
            return False

        text = heard.get("text")
        if not text or is_backchannel(text):
            return False
        self.hub.publish(
            "utterance",
            text=text,
            duration_s=heard["duration_s"],
            session=session,
            barge_in=True,
        )
        return True

    def set_mod(
        self,
        session: str,
        *,
        attached: bool,
        speak_mode: str = "all",
        aliases: Sequence[str] = (),
    ) -> Result:
        """Note that a hands-free mod is attached to a session, or gone.

        Parameters
        ----------
        session : str
            The session the mod runs in.
        attached : bool
            True when the mod is there. The note lasts ``MOD_TTL_S``, so the mod repeats it
            while it runs, and a session that died without saying goodbye is forgotten.
        speak_mode : str, optional
            ``all``, ``final`` or ``off``: what the mod speaks. Only ``all`` makes the MCP
            ``speak`` tool and the end-of-turn reading stay quiet for the session, since the
            mod already says every reply as it is written.
        aliases : Sequence of str, optional
            Other ids the mod's process goes by: after a ``/resume`` or ``/clear`` Claude Code's
            hooks name the conversation now bound, while the mod (and the MCP server) keep the
            id the process started with. A hook's ``working`` or a ``stop`` naming one of these
            is taken as the mod's own session. At most ``MAX_ALIASES``, the newest kept.

        Returns
        -------
        dict
            ``attached`` and ``speak_mode``.

        Raises
        ------
        ServiceError
            400 for a blank session or a mode that is not ``all``, ``final`` or ``off``.
        """
        cleaned = self._session(session)
        if cleaned is None or speak_mode not in SPEAK_MODES:
            raise ServiceError(400, "bad_request", f"speak_mode must be one of {SPEAK_MODES}")
        names = [n for n in (self._session(a) for a in aliases) if n is not None and n != cleaned]
        with self._cond:
            for alias in [a for a, owner in self._aliases.items() if owner == cleaned]:
                del self._aliases[alias]
            if attached:
                self._mods[cleaned] = (speak_mode, self._clock() + MOD_TTL_S)
                for alias in names[-MAX_ALIASES:]:
                    self._aliases[alias] = cleaned
            else:
                self._mods.pop(cleaned, None)
        return {"attached": attached, "speak_mode": speak_mode}

    def _live_mods(self) -> list[str]:
        """List the sessions whose mod is attached, dropping expired notes. Holds ``_cond``."""
        now = self._clock()
        for name in [n for n, (_, until) in self._mods.items() if until <= now]:
            del self._mods[name]
        return sorted(self._mods)

    def _mod_speaks(self, session: str | None) -> bool:
        cleaned = self._session(session)
        if cleaned is None:
            return False
        with self._cond:
            self._live_mods()
            mod = self._mods.get(cleaned)
        return mod is not None and mod[0] == "all"

    def listen(self, *, session: str | None = None, timeout_s: float | None = None) -> Result:
        """Listen for one utterance.

        Parameters
        ----------
        session : str or None, optional
            The calling session, which takes the floor.
        timeout_s : float or None, optional
            Give up when speech has not started in this many seconds.

        Returns
        -------
        dict
            ``text`` and ``duration_s``; ``text`` is None for nothing heard, and the result
            carries ``muted`` when the daemon is muted (it returns at once).

        Raises
        ------
        ServiceError
            502 when recognition failed (``fatal`` for a refused key), 503 for audio trouble.
        """
        with self._foreground_call(session) as call:
            return self._listen(timeout_s, call)

    def converse(
        self,
        text: str,
        *,
        session: str | None = None,
        listen: bool = True,
        timeout_s: float | None = None,
    ) -> Result:
        """Speak, then listen for the answer.

        Parameters
        ----------
        text : str
            What to say.
        session : str or None, optional
            The calling session, which takes the floor.
        listen : bool, optional
            Listen after speaking. The engine starts from the speech that interrupted the
            reply, when there was one.
        timeout_s : float or None, optional
            The listen's timeout.

        Returns
        -------
        dict
            ``speak`` (as ``speak`` returns it) and ``listen`` (as ``listen`` returns it, or
            None when it did not listen: the speech was stopped or failed, or ``listen`` is off).

        Raises
        ------
        ServiceError
            As ``speak`` and ``listen``.
        """
        if not text.strip():
            raise ServiceError(400, "bad_request", "text must not be blank")
        self._note_spoke(session)
        with self._foreground_call(session) as call:
            spoken = self._speak_noted(text, call, session, then_listen=listen)
            heard = None
            if listen and spoken["interrupted_by"] != "stop" and spoken["error"] is None:
                heard = self._listen(timeout_s, call)
            return {"speak": spoken, "listen": heard}

    # -- holding phrases -----------------------------------------------------------------

    def working(
        self,
        session: str,
        *,
        tool: str | None = None,
        tool_input: dict[str, object] | None = None,
        done: bool = False,
        at: float | None = None,
        tool_id: str | None = None,
        finished: bool = False,
    ) -> Result:
        """Note what a session's Claude is doing, for the holding phrases.

        Parameters
        ----------
        session : str
            The Claude Code session.
        tool : str or None, optional
            The tool that is starting (the plugin's ``PreToolUse`` hook).
        tool_input : dict or None, optional
            The few short fields of its input that a phrase can name (file, command, pattern).
        done : bool, optional
            The turn is over (the ``Stop`` hook): no more phrases for it.
        at : float or None, optional
            When the hook started, in epoch seconds. Hooks run in the background, so a tool
            from before the turn's end, or an end from before its latest tool, is ignored.
        tool_id : str or None, optional
            The tool call's id, so its start and its end are paired. The tool name when None.
        finished : bool, optional
            The tool finished (the ``PostToolUse`` hook). Phrases are said only while a tool
            runs, so Claude writing its reply between tools is never taken for a wait.

        Returns
        -------
        dict
            ``holding``: True while phrases may be said for the turn. They are only said for
            a session with a hands-free mod attached that speaks (``speak_mode`` not ``off``).

        Raises
        ------
        ServiceError
            400 for a blank session.
        """
        cleaned = self._session(session)
        if cleaned is None:
            raise ServiceError(400, "bad_request", "session must be 1 to 200 characters")
        tool = (tool or "").strip() or None  # a blank tool name is no tool
        activity = None if done or tool is None else describe(tool, tool_input)
        key = (tool_id or "").strip() or tool or ""
        holding = idle = False
        with self._cond:
            cleaned = self._hook_session(cleaned)
            if finished and not done:
                self._holding.tool_done(cleaned, self._clock(), key)
                holding = cleaned in self._holding.sessions
                idle = not self._holding.running(cleaned)
        if finished and not done:
            if idle:  # the last tool ended: a phrase about it would be stale
                self._stop_holding(cleaned)
            return {"holding": holding}
        with self._cond:
            ending = done or not self._mod_voices(cleaned)
            if ending:
                if not done:
                    _log.info("holding: no speaking mod for %s, so no phrases", cleaned)
                self._holding.done(cleaned, at)
                holding = cleaned in self._holding.sessions
        if ending:
            if not holding:  # the turn ended: a phrase still being said ends with it
                self._stop_holding(cleaned)
            return {"holding": holding}
        with self._cond:
            if activity is None or not self._holding.enabled:  # voice tools speak for themselves
                return {"holding": cleaned in self._holding.sessions}
            if not self._holding.tool(cleaned, activity, self._clock(), at, key):
                _log.info("holding: ignored a late %s for %s", tool, cleaned)
                return {"holding": False}
            # Every tool, so the log shows the hook reached the daemon before any phrase is due.
            _log.info("holding: %s runs %s", cleaned, tool)
            if self._holding_thread is None and not self._closed.is_set():
                self._holding_thread = threading.Thread(
                    target=self._holding_loop, name="daemon-holding", daemon=True
                )
                self._holding_thread.start()
        return {"holding": True}

    def _hook_session(self, session: str) -> str:
        """Return the session a hook's id stands for. Holds ``_cond``.

        A resumed Claude Code session gives its hooks the id of the conversation it resumed,
        while its mod attaches under the id of the new process, so the two can differ. A hook
        id with no mod is taken to be the one speaking mod's, when exactly one is attached;
        with several, which one is meant cannot be told, and the id is kept.
        """
        mods = self._live_mods()
        if session in mods:
            return session
        owner = self._alias_owner(session)
        if owner is not None:
            return owner
        speaking = [name for name in mods if self._mods[name][0] != "off"]
        if len(speaking) == 1:
            return speaking[0]
        return session

    def _alias_owner(self, session: str | None) -> str | None:
        """Return the attached mod's session that ``session`` is a later id of. Holds ``_cond``."""
        if session is None:
            return None
        owner = self._aliases.get(session)
        return owner if owner is not None and owner in self._live_mods() else None

    def _mod_voices(self, session: str) -> bool:
        """Say whether a mod that speaks is attached to ``session``. Holds ``_cond``."""
        self._live_mods()
        mod = self._mods.get(session)
        return mod is not None and mod[0] != "off"

    def _holding_loop(self) -> None:
        while not self._closed.wait(self._holding_tick_s):
            now = self._clock()
            with self._cond:
                # Speech, a foreground listen, or a reply still streaming in is not silence.
                # The always-on loop's own listen is.
                busy = (
                    self._engine.state == "speaking"
                    or self._foreground > 0
                    or any(owner in self._holding.sessions for owner, _ in self._streams)
                )
                if busy:
                    self._holding.heard(now)
                    continue
                due = self._holding.due(now)
                if due is None:
                    continue
                session, activity, level = due
                self._holding.said(session, now)
                if not self._mod_voices(session):
                    self._holding.done(session)
                    continue
                phrase = self._picker.pick(activity, level)
                turn = self._holding.turn(session)
            self._say_holding(session, phrase, turn)

    def _say_holding(self, session: str, phrase: str, turn: object) -> None:
        """Say a holding phrase for ``session``. It never counts as the session having spoken.

        The turn is checked again once the call is registered: a stop or an end that came
        before then has ended the turn (a new turn of the session is not the one the phrase
        was picked for), and one that comes after it stops the call.
        """
        try:
            with self._foreground_call(session, claim=False) as call:
                with self._cond:
                    if (
                        self._closed.is_set()
                        or self._holding.turn(session) is not turn
                        or not self._holding.running(session)
                    ):
                        return
                    # Claude's reply began meanwhile: it has the speaker, the phrase is moot.
                    if any(owner == session for owner, _ in self._streams):
                        return
                    self._holding_call = call
                done = self._speak(phrase, call, then_listen=True)
                # Words said over the phrase are taken now, in the same call, as a streamed
                # reply's are, so the next speech cannot drop them.
                if done["interrupted_by"] == "barge_in":
                    self._hear_interruption(call)
            _log.info("holding phrase for %s: %r, heard %r", session, phrase, done["heard"])
            if done["heard"]:
                self.hub.publish("holding", session=session, text=phrase)
        except Exception as e:  # noqa: BLE001 - one failed phrase must not end the holding loop
            _log.info("holding phrase not said: %s", e)
        finally:
            with self._cond:
                self._holding_call = None
                self._holding.heard(self._clock())

    def _stop_holding(self, session: str | None) -> None:
        """Stop the phrase being said for ``session`` (any session when None), if one is."""
        self._stop_calls(
            lambda c: c is self._holding_call and (session is None or c.session == session)
        )

    def play(self, sound: str) -> Result:
        """Play an earcon through the engine, so the echo canceller hears it.

        Parameters
        ----------
        sound : str
            One of ``earcons.EARCONS``: ``ready``, ``done``, ``attention`` or ``error``.

        Returns
        -------
        dict
            ``accepted``: True, at once. The sound plays on a worker thread. It is dropped
            while a ``speak``, ``listen`` or ``converse`` runs, so it never lands in the gap
            between a converse's speech and its listen, and when anything else keeps the
            engine busy for more than a moment.

        Raises
        ------
        ServiceError
            400 for a sound the daemon does not have.
        """
        if sound not in EARCONS:
            raise ServiceError(400, "bad_request", f"sound must be one of {', '.join(EARCONS)}")
        with self._cond:
            busy = self._foreground > 0
        if busy:
            _log.debug("dropped the %s earcon: a foreground call is running", sound)
            return {"accepted": True}
        pcm = render(sound)

        def background() -> None:
            try:
                self._engine.play(pcm, sample_rate=SAMPLE_RATE)
            except (OSError, RuntimeError) as e:  # an earcon is never worth an error event
                _log.warning("could not play the %s earcon: %s", sound, e)
            finally:
                self._refresh_state()  # the engine's Speaking published the start

        threading.Thread(target=background, name="daemon-earcon", daemon=True).start()
        return {"accepted": True}

    # -- control -------------------------------------------------------------------------

    def stop(self, *, session: str | None = None) -> Result:
        """Stop speech and listening, and end a toggle listen.

        Parameters
        ----------
        session : str or None, optional
            Stop only this session's calls and speech streams: what it asked the daemon to
            speak, listen to or converse, which includes whatever of it is audible now, and
            the toggle listen when this session holds the floor, since that would be
            addressed to it. Other sessions' queued and running speech is left alone. Stops
            everything when None.

        Returns
        -------
        dict
            ``stopped``: True. An always-on loop stays armed. It also ends the speech streams
            stopped and their sessions' holding phrases, and forgets which sessions spoke,
            since a stop (the plugin's Interrupt hook) ends a turn that has no Stop.

        Raises
        ------
        ServiceError
            400 when ``session`` is blank or too long.
        """
        cleaned = self._session(session)
        with self._cond:
            # A hook after a /resume names the conversation's new id: stop the mod's session.
            cleaned = self._alias_owner(cleaned) or cleaned
            self._holding.done(cleaned, time.time())
            if cleaned is None:
                self._spoke.clear()
            else:
                self._spoke.discard(cleaned)
            worker = self._worker
            streams = [
                stream
                for (owner, _), stream in self._streams.items()
                if cleaned is None or owner == cleaned
            ]
            floor = self._floor
        for stream in streams:
            stream.cancel()
        if worker is not None and worker.one_shot and (cleaned is None or cleaned == floor):
            self.disarm()
        if cleaned is None:
            self._stop_calls(lambda _c: True)  # also the ones between a speak and its listen
            self._engine.stop()
        else:
            self._stop_calls(lambda c: c.session == cleaned and not c.background)
        return {"stopped": True}

    def set_muted(self, muted: bool) -> Result:
        """Mute or unmute listening.

        Parameters
        ----------
        muted : bool
            True to stop listening: a listen in progress ends, a toggle ``arm`` is disarmed,
            ``listen`` returns at once with no text and the always-on loop pauses. Speaking is
            not affected, nor is any speech another session has queued.

        Returns
        -------
        dict
            ``muted``.
        """
        with self._cond:
            changed = self._muted != muted
            self._muted = muted
            toggle = muted and self._worker is not None and self._worker.one_shot
            self._cond.notify_all()
        if muted:  # only the calls that are listening: a speech is never cut off by a mute
            self._stop_calls(lambda c: c.phase == "listen")
        if toggle:  # before answering, so a status or an arm right after sees it disarmed
            self.disarm()
        if changed:
            self.hub.publish("muted", muted=muted)
        self._refresh_state()
        return {"muted": muted}

    def set_voice(self, voice_id: str) -> Result:
        """Speak in another voice from the next call on.

        Parameters
        ----------
        voice_id : str
            A Fish voice id.

        Returns
        -------
        dict
            ``voice_id`` in effect.

        Raises
        ------
        ServiceError
            400 when it is blank.
        """
        try:
            self._engine.set_voice(voice_id)
        except ValueError as e:
            raise ServiceError(400, "bad_request", str(e)) from e
        self.hub.publish("voice", voice_id=self._engine.voice_id)
        return {"voice_id": self._engine.voice_id}

    def set_listen_mode(self, mode: str) -> Result:
        """Switch between ``toggle`` and ``always-on`` listening while the daemon runs.

        A change ends the background listen that is running, since a toggle listen and the
        always-on loop are different workers; a change to the mode already in effect does
        nothing. Switching never arms: the caller arms afterwards when it wants to listen.

        Parameters
        ----------
        mode : {"toggle", "always-on"}
            The listening mode from now on.

        Returns
        -------
        dict
            ``listen_mode`` in effect and ``armed``.

        Raises
        ------
        ServiceError
            400 when the mode is neither of the two.
        """
        chosen = next((m for m in LISTEN_MODES if m == mode), None)
        if chosen is None:
            raise ServiceError(400, "bad_request", f"mode must be one of {', '.join(LISTEN_MODES)}")
        with self._cond:
            changed = chosen != self._config.listen_mode
            self._config = replace(self._config, listen_mode=chosen)
        if changed:
            self.disarm()
            self.hub.publish("listen_mode", listen_mode=chosen)
        with self._cond:
            armed = self._worker is not None
        return {"listen_mode": chosen, "armed": armed}

    def request_shutdown(self) -> Result:
        """Ask the daemon to exit: end the background listen and wake the server loop.

        Returns
        -------
        dict
            ``shutting_down``: True.
        """
        self.disarm()
        self._engine.stop()
        self.shutdown_requested.set()
        return {"shutting_down": True}

    def close(self) -> None:
        """Stop the background listen, the holding phrases and the subscription to events."""
        self._closed.set()
        self._stop_holding(None)
        self.disarm()
        self._unsubscribe()

    # -- arming --------------------------------------------------------------------------

    def arm(self, *, timeout_s: float | None = None) -> Result:
        """Start listening in the background.

        Parameters
        ----------
        timeout_s : float or None, optional
            Toggle mode only: stop listening after this many seconds without an utterance,
            time paused for a foreground call included. Ignored in ``always-on`` mode.

        Returns
        -------
        dict
            ``armed`` and ``listen_mode``. In ``toggle`` mode a call while armed disarms
            instead (the second press of the key), with ``toggled_off`` True. In ``always-on``
            mode a call while armed changes nothing, and arming while muted is allowed: the
            loop waits for the unmute.

        Raises
        ------
        ServiceError
            409 when muted in ``toggle`` mode, or when the listening mode changed while arming.
        """
        with self._cond:
            mode = self._config.listen_mode
            if self._worker is not None:
                if mode == "always-on":
                    return {"armed": True, "listen_mode": mode}
                toggled = True
            else:
                toggled = False
                if self._muted and mode == "toggle":
                    raise ServiceError(409, "muted", "unmute before arming")
        if toggled:
            self.disarm()
            return {"armed": False, "listen_mode": mode, "toggled_off": True}
        one_shot = mode == "toggle"
        deadline = None if timeout_s is None or not one_shot else self._clock() + timeout_s
        worker = _Worker(one_shot=one_shot, deadline=deadline)
        with self._cond:
            if self._worker is not None:  # another request armed first
                return {"armed": True, "listen_mode": mode}
            if self._config.listen_mode != mode:  # set_listen_mode ran meanwhile
                raise ServiceError(409, "mode_changed", "the listening mode changed; arm again")
            self._worker = worker
        worker.thread = threading.Thread(
            target=self._work, args=(worker,), name="daemon-listen", daemon=True
        )
        worker.thread.start()
        self.hub.publish("armed", armed=True, listen_mode=mode)
        return {"armed": True, "listen_mode": mode}

    def disarm(self) -> Result:
        """Stop the background listen.

        Returns
        -------
        dict
            ``armed``: False.
        """
        with self._cond:
            worker = self._worker
            if worker is not None:
                worker.stop.set()
                self._cond.notify_all()
        thread = None if worker is None else worker.thread
        if thread is None or thread is threading.current_thread():
            return {"armed": False}
        deadline = time.monotonic() + LISTEN_SLICE_S * 5
        self._end_worker_listen(lambda: thread.is_alive() and time.monotonic() < deadline)
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return {"armed": False}

    def _finish(self, worker: _Worker) -> None:
        with self._cond:
            if self._worker is worker:
                self._worker = None
        self.hub.publish("armed", armed=False, listen_mode=self._config.listen_mode)
        self._refresh_state()

    def _paused(self, worker: _Worker) -> bool:
        return self._muted or self._foreground > 0 or worker.stop.is_set()

    def _work(self, worker: _Worker) -> None:
        try:
            self._work_loop(worker)
        except Exception:  # noqa: BLE001 - a bug here must end the listen, not the daemon
            _log.exception("the background listen failed")
            self.hub.publish("error", code="internal", message="the background listen failed")
        finally:
            self._finish(worker)

    def _work_loop(self, worker: _Worker) -> None:
        failures = 0
        while not worker.stop.is_set():
            if worker.deadline is not None and self._clock() >= worker.deadline:
                return
            with self._cond:
                while self._paused(worker) and not worker.stop.is_set():
                    if worker.one_shot and self._muted:
                        return  # muting ends a toggle listen, as arming while muted is refused
                    if worker.deadline is not None and self._clock() >= worker.deadline:
                        return
                    self._cond.wait(LISTEN_SLICE_S)
                if worker.stop.is_set():
                    return
                self._worker_listening = True
                listen_call = _Call(CallHandle(), None, phase="listen", background=True)
                self._calls.add(listen_call)
            wait = LISTEN_SLICE_S
            if worker.deadline is not None:
                wait = max(0.0, min(wait, worker.deadline - self._clock()))
            try:
                said = self._engine.listen(wait, call=listen_call.handle)
            except (RecognitionError, OSError, RuntimeError, ValueError) as e:
                failure = self._engine_failure(e)
                self.hub.publish(
                    "error", code=failure.code, message=str(failure), fatal=failure.fatal
                )
                if worker.one_shot or failure.fatal or failure.status != 502:
                    return
                worker.stop.wait(min(_MAX_RETRY_S, _RETRY_S * 2**failures))
                failures = min(failures + 1, 16)
                continue
            finally:
                with self._cond:
                    self._worker_listening = False
                    self._calls.discard(listen_call)
                    self._cond.notify_all()
                self._refresh_state()
            failures = 0
            if said is not None:
                self.hub.publish(
                    "utterance", text=said.text, duration_s=said.duration_s, session=self._floor
                )
                if worker.one_shot:
                    return
