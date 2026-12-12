"""The daemon's behaviour with no HTTP in it: speak, listen, converse, mute, floor and arming."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable, Generator
from typing import Any, Final

from fish_audio_suite_daemon._version import read_version
from fish_audio_suite_daemon.config import DaemonConfig
from fish_audio_suite_daemon.earcons import EARCONS, SAMPLE_RATE, render
from fish_audio_suite_daemon.engine_port import EnginePort
from fish_audio_suite_daemon.hub import EventHub
from fish_audio_suite_daemon.protocol import PROTOCOL, DaemonState
from fish_audio_suite_voice import PortAudioMissingError, RecognitionError, SpeakResult
from fish_audio_suite_voice.session.events import Dropped, Event, Interim, Listening, Speaking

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
    ) -> None:
        self.hub: EventHub = hub or EventHub()
        self.shutdown_requested: threading.Event = threading.Event()
        self._engine = engine
        self._config = config
        self._clock = clock
        self._cond = threading.Condition()
        self._muted = False
        self._floor: str | None = None
        self._spoke: set[str] = set()  # sessions that spoke since their last final speech
        self._foreground = 0
        self._listening = 0  # engine.listen calls this service has in flight
        self._worker_listening = False
        self._worker: _Worker | None = None
        self._last_state: DaemonState | None = None
        self._last_activity = clock()
        self._unsubscribe = engine.subscribe(self._on_engine_event)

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
            ``state``, ``listen_mode``, ``armed``, ``muted``, ``voice_id``, ``floor``,
            ``protocol``, ``version`` and ``pid``.
        """
        with self._cond:
            armed = self._worker is not None
            floor = self._floor
            muted = self._muted
        return {
            "state": self.state,
            "listen_mode": self._config.listen_mode,
            "armed": armed,
            "muted": muted,
            "voice_id": self._engine.voice_id,
            "floor": floor,
            "protocol": PROTOCOL,
            "version": read_version(),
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
    def _foreground_call(self, session: str | None) -> Generator[str | None]:
        """Run a call with the mic to itself, and yield whom its events name.

        That is the calling session, or the floor holder when the call named none.
        """
        cleaned = self._session(session)
        self._claim(cleaned)
        with self._cond:
            self._foreground += 1
            caller = cleaned if cleaned is not None else self._floor
        try:
            self._end_worker_listen(lambda: True)
            yield caller
        finally:
            with self._cond:
                self._foreground -= 1
                self._cond.notify_all()
            self._refresh_state()

    def _end_worker_listen(self, waiting: Callable[[], bool]) -> None:
        """Stop the background listen's engine call, again and again, until it has returned.

        A single ``engine.stop`` can land after the worker flagged its listen but before the
        engine registered it, and is then lost; the listen would hold the mic, and take what
        the user says, for a whole utterance. ``waiting`` says whether to keep at it.
        """
        while waiting():
            with self._cond:
                if not self._worker_listening:
                    return
            self._engine.stop()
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

    def _speak(self, text: str, session: str | None) -> Result:
        try:
            result = self._engine.speak(text)
        except (OSError, RuntimeError, ValueError) as e:
            failure = self._engine_failure(e)
            self.hub.publish("error", code=failure.code, message=str(failure))
            raise failure from e
        done = _speak_dict(result)
        self.hub.publish("speak_done", session=session, **done)
        if result.interrupted_by == "barge_in":
            self.hub.publish("barge_in", heard=result.heard, session=session)
        return done

    def _listen(self, timeout_s: float | None) -> Result:
        with self._cond:
            if self._muted:
                return {"text": None, "muted": True}
            self._listening += 1
        try:
            said = self._engine.listen(timeout_s)
        except (RecognitionError, OSError, RuntimeError, ValueError) as e:
            raise self._engine_failure(e) from e
        finally:
            with self._cond:
                self._listening -= 1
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

    def _speak_noted(self, text: str, caller: str | None, session: str | None) -> Result:
        """Speak for a session noted as having spoken, and forget the note if nothing was heard.

        The note is taken before the speech starts, so a final speech that arrives while it
        plays is still skipped; a speech that fails or plays nothing does not count.
        """
        try:
            done = self._speak(text, caller)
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
        self, text: str, *, session: str | None = None, wait: bool = True, final: bool = False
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
            user has already heard from it this turn.

        Returns
        -------
        dict
            ``completed``, ``heard``, ``interrupted_by`` and ``error``; or ``accepted`` when
            ``wait`` is False. A skipped final speech also carries ``skipped``: True.

        Raises
        ------
        ServiceError
            400 for a blank text or session, 503 when audio is unavailable or the engine closed.
        """
        if not text.strip():
            raise ServiceError(400, "bad_request", "text must not be blank")
        if final and self._spoke_since_final(session):
            if not wait:
                return {"accepted": True, "skipped": True}
            done = {"completed": True, "heard": "", "interrupted_by": None, "error": None}
            return {**done, "skipped": True}
        if not final:
            self._note_spoke(session)

        def speak(text: str, caller: str | None) -> Result:
            if final:
                return self._speak(text, caller)
            return self._speak_noted(text, caller, session)

        if wait:
            with self._foreground_call(session) as caller:
                return speak(text, caller)
        context = self._foreground_call(session)
        caller = context.__enter__()

        def background() -> None:
            try:
                speak(text, caller)
            except ServiceError as e:
                _log.warning("background speech failed: %s", e)
            finally:
                context.__exit__(None, None, None)

        threading.Thread(target=background, name="daemon-speak", daemon=True).start()
        return {"accepted": True}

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
        with self._foreground_call(session):
            return self._listen(timeout_s)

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
        with self._foreground_call(session) as caller:
            spoken = self._speak_noted(text, caller, session)
            heard = None
            if listen and spoken["interrupted_by"] != "stop" and spoken["error"] is None:
                heard = self._listen(timeout_s)
            return {"speak": spoken, "listen": heard}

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

    def stop(self) -> Result:
        """Stop the speech or the listen in progress, and end a toggle listen.

        Returns
        -------
        dict
            ``stopped``: True. An always-on loop stays armed. It also forgets which sessions
            spoke, since a stop (the plugin's Interrupt hook) ends a turn that has no Stop.
        """
        with self._cond:
            self._spoke.clear()
            worker = self._worker
        if worker is not None and worker.one_shot:
            self.disarm()
        self._engine.stop()
        return {"stopped": True}

    def set_muted(self, muted: bool) -> Result:
        """Mute or unmute listening.

        Parameters
        ----------
        muted : bool
            True to stop listening: a listen in progress ends, a toggle ``arm`` is disarmed,
            ``listen`` returns at once with no text and the always-on loop pauses. Speaking is
            not affected.

        Returns
        -------
        dict
            ``muted``.
        """
        with self._cond:
            changed = self._muted != muted
            self._muted = muted
            interrupt = muted and self._listening > 0
            toggle = muted and self._worker is not None and self._worker.one_shot
            self._cond.notify_all()
        if interrupt:
            self._engine.stop()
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
        """Stop the background listen and the subscription to the engine's events."""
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
            409 when muted in ``toggle`` mode.
        """
        mode = self._config.listen_mode
        with self._cond:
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
                self._listening += 1
            wait = LISTEN_SLICE_S
            if worker.deadline is not None:
                wait = max(0.0, min(wait, worker.deadline - self._clock()))
            try:
                said = self._engine.listen(wait)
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
                    self._listening -= 1
                    self._cond.notify_all()
                self._refresh_state()
            failures = 0
            if said is not None:
                self.hub.publish(
                    "utterance", text=said.text, duration_s=said.duration_s, session=self._floor
                )
                if worker.one_shot:
                    return
