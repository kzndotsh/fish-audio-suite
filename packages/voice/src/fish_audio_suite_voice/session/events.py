"""What happens in a voice session, as events a display can follow.

The duplex loop reports each step here and prints nothing itself. The plain terminal
display (``cli.console_sink``) and the full-screen app (``cli.tui``) are both subscribers, so
each sees the same facts.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from time import monotonic
from typing import Final, Literal

from fish_audio_suite_voice.logutil.debug import debug, warn
from fish_audio_suite_voice.session.conversation import Turn
from fish_audio_suite_voice.session.latency import LatencySnapshot

__all__ = [
    "DEFAULT_KEYS",
    "DROP_REASONS",
    "EVENTS",
    "BargedIn",
    "Bye",
    "ChatShown",
    "DropReason",
    "Dropped",
    "Event",
    "EventBus",
    "EventQueue",
    "ExitCode",
    "Heard",
    "Interim",
    "Listening",
    "LogLine",
    "MicLevel",
    "Notice",
    "OutputLevel",
    "ReplyEnd",
    "ReplyHeard",
    "ReplyToken",
    "SessionAction",
    "SessionState",
    "Speaking",
    "TurnEnded",
    "available_actions",
    "dropped",
    "next_state",
    "notice",
]


def _now() -> float:
    return monotonic()


@dataclass(frozen=True, slots=True)
class Listening:
    """The mic is open and waiting for the user.

    Attributes
    ----------
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class Heard:
    """A line will be answered: speech recognition returned it, or the user typed it.

    Attributes
    ----------
    text : str
        The transcript, or the typed text.
    asr_ms : float
        How long recognition took: the Fish ASR request, or from the last speech until
        the recogniser's text was final. 0 for typed text.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    text: str
    asr_ms: float
    at: float = field(default_factory=_now, compare=False, kw_only=True)


# Why speech that was heard is not answered. One closed set across both recognisers.
DropReason = Literal["backchannel", "filler", "hallucination", "repeat", "nonuser", "not_done"]
DROP_REASONS: Final[tuple[DropReason, ...]] = (
    "backchannel",
    "filler",
    "hallucination",
    "repeat",
    "nonuser",
    "not_done",
)


@dataclass(frozen=True, slots=True)
class Dropped:
    """Speech was heard and not answered, and why.

    Attributes
    ----------
    reason : {"backchannel", "filler", "hallucination", "repeat", "nonuser", "not_done"}
        ``backchannel``: a "mm-hm" or "yeah" said over the reply, which means go on.
        ``filler``: only a hesitation sound ("um") on a turn of its own. ``hallucination``:
        words speech recognition makes up from noise. ``repeat``: a stale copy of the
        previous line. ``nonuser``: the recogniser judged it was not the user's turn
        (noise, another voice). ``not_done``: a turn judge held the turn open.
    chars : int
        How long the dropped words were, 0 when there were none or the recogniser gave none
        (Fish's barge-in verdict carries no words). The words themselves are not kept.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    reason: DropReason
    chars: int = 0
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class Interim:
    """The words of what the user is saying, so far, while they are still saying it.

    Attributes
    ----------
    text : str
        Everything recognised in this turn up to now. Each event replaces the one before.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.

    Notes
    -----
    Only a recogniser that streams makes these. ``Heard`` still ends the turn with the
    final line.
    """

    text: str
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class ReplyToken:
    """One piece of the model's reply, as it arrives.

    Attributes
    ----------
    text : str
        The piece. Joined in order, the pieces make the reply.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    text: str
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class ReplyEnd:
    """The model finished, or was cut off.

    Attributes
    ----------
    text : str
        The whole reply as written, which may be empty.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    text: str
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class Speaking:
    """The first audio of a reply reached the speaker.

    Attributes
    ----------
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class BargedIn:
    """The user spoke over the reply and the gate stopped it.

    Attributes
    ----------
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class MicLevel:
    """How loud the mic is, about every 90 ms while listen or barge-in reads it.

    Attributes
    ----------
    rms : float
        RMS of the latest frame, after mic cleanup.
    need : float
        The level a frame has to reach to count as speech.
    source : {"listen", "barge"}
        Whether the mic is waiting for the user or watching for an interruption.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    rms: float
    need: float
    source: Literal["listen", "barge"]
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class OutputLevel:
    """How loud the reply being played is, a few times a second while it plays.

    Attributes
    ----------
    rms : float
        RMS of the latest slice of audio sent to the speaker.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.

    Notes
    -----
    It is taken as each slice goes to the device, so it leads what is heard by the
    device's buffer, usually a few tens of milliseconds.
    """

    rms: float
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class ReplyHeard:
    """How much of the reply being played the user has heard, a few times a second.

    Attributes
    ----------
    chars : int
        Characters of the reply heard so far, its cues left out: the same estimate the
        record is cut to after a barge-in (``tts.played_text``), from the audio the device
        has played. 0 when playback is about to start.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.

    Notes
    -----
    It comes only from a sink that plays PCM on the sound card, from where each slice is
    played, at most ten times a second, and only when the count has grown. Each one holds
    the whole count, so a dropped one costs nothing. A reply's playback is over at
    ``TurnEnded``, or when the user talks over it (``BargedIn``).
    """

    chars: int
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class LogLine:
    """One log line, for a display that cannot share the terminal with stderr.

    Attributes
    ----------
    level : str
        ``DEBUG``, ``INFO``, ``WARNING`` or ``ERROR``.
    tag : str
        The part of the message before its first dot or space, such as ``tts``.
    text : str
        The message.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    level: str
    tag: str
    text: str
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class Notice:
    """A short status line about the session, such as a retry or a silent reply.

    Attributes
    ----------
    text : str
        The message, without padding.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    text: str
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class TurnEnded:
    """A turn is over, after playback finished or was cut off.

    Attributes
    ----------
    snapshot : LatencySnapshot
        The timings of the turn.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    snapshot: LatencySnapshot
    at: float = field(default_factory=_now, compare=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class ChatShown:
    """The chat's record as it stands between turns, for a display to draw whole.

    Attributes
    ----------
    chat_id : str
        The conversation's id. A new id means another chat was opened.
    turns : tuple of Turn
        Every turn, oldest first, hidden ones included. Turns are immutable, so this is a
        snapshot the session can go on changing behind.
    sent : frozenset of str
        The ids of the turns the next request sends the model. A turn not in it is hidden,
        or older than ``FISH_VOICE_HISTORY_TURNS`` keeps.
    file : Path or None
        Where the chat is saved. None when chats are not saved.
    title : str
        The chat's title (``chat_store.chat_title``): the name the user gave it, or else
        its first line. Empty when it has neither.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.

    Notes
    -----
    The session sends it when it starts, after each turn is recorded, and after each change
    the user asks for.
    """

    chat_id: str
    turns: tuple[Turn, ...]
    sent: frozenset[str]
    file: Path | None = None
    title: str = ""
    at: float = field(default_factory=_now, compare=False, kw_only=True)


class ExitCode(IntEnum):
    """How a session ended, as the process exit code ``fish-voice`` returns."""

    OK = 0
    """A normal quit."""
    # What Python itself exits with after an uncaught exception.
    CRASH = 1
    """The session raised an unexpected exception."""
    FATAL = 2
    """A fatal error, such as a bad key, missing PortAudio or an unusable chat model."""


@dataclass(frozen=True, slots=True)
class Bye:
    """The session is over, sent once however it ended.

    Attributes
    ----------
    code : ExitCode
        How it ended.
    at : float
        ``time.monotonic()`` when the event was made. Not part of equality.
    """

    code: ExitCode = ExitCode.OK
    at: float = field(default_factory=_now, compare=False, kw_only=True)


class SessionState(StrEnum):
    """What the session is doing, as a person would say it."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class SessionAction(StrEnum):
    """Something a person can ask a session to do."""

    SEND = "send"
    INTERRUPT = "interrupt"
    MUTE = "mute"
    UNMUTE = "unmute"
    QUIT = "quit"


# Keys a terminal always passes on: Enter, Escape, function keys and Ctrl with a letter
# that is not also another key. Not Ctrl+C (copy in a UI, interrupt in a shell), not
# Ctrl+I or Ctrl+M (a terminal sends them as Tab and Enter), and nothing with Cmd,
# Option or the Windows key, which usually never arrive. Mute and unmute share a key.
DEFAULT_KEYS: Final[Mapping[SessionAction, str]] = {
    SessionAction.SEND: "enter",
    SessionAction.INTERRUPT: "escape",
    SessionAction.MUTE: "f2",
    SessionAction.UNMUTE: "f2",
    SessionAction.QUIT: "ctrl+q",
}


type Event = (
    Listening
    | Heard
    | Dropped
    | Interim
    | ReplyToken
    | ReplyEnd
    | Speaking
    | BargedIn
    | MicLevel
    | OutputLevel
    | ReplyHeard
    | LogLine
    | Notice
    | TurnEnded
    | ChatShown
    | Bye
)

# Events that may be dropped when a consumer falls behind. Everything else is
# a fact about the conversation and is never dropped.
_DROPPABLE: Final = (MicLevel, OutputLevel, ReplyHeard, Interim, LogLine)


def next_state(state: SessionState, event: Event) -> SessionState:
    """Return the state after ``event``.

    Parameters
    ----------
    state : SessionState
        The state before.
    event : Event
        What just happened.

    Returns
    -------
    SessionState
        The new state. Events that do not change it return ``state``.
    """
    match event:
        case Listening():
            return SessionState.LISTENING
        case Heard():
            return SessionState.THINKING
        case Speaking():
            return SessionState.SPEAKING
        case BargedIn():
            return SessionState.LISTENING
        case TurnEnded() | Bye():
            return SessionState.IDLE
        case _:
            return state


def available_actions(state: SessionState, *, muted: bool) -> frozenset[SessionAction]:
    """Return the actions that depend on the state, so a display shows only those keys.

    Parameters
    ----------
    state : SessionState
        What the session is doing.
    muted : bool
        Whether the mic is held closed.

    Returns
    -------
    frozenset of SessionAction
        Interrupting applies only while the model is thinking or the reply is playing,
        and muting offers the opposite of the current setting. Sending a line and
        quitting always apply, so they are not listed.
    """
    actions = {SessionAction.UNMUTE if muted else SessionAction.MUTE}
    if state in (SessionState.THINKING, SessionState.SPEAKING):
        actions.add(SessionAction.INTERRUPT)
    return frozenset(actions)


class _Subscription:
    """One call to ``subscribe``, so the same callback can subscribe twice."""

    __slots__ = ("callback",)

    def __init__(self, callback: Callable[[Event], None]) -> None:
        self.callback = callback


class EventBus:
    """Hands each event to every subscriber, in the order they subscribed.

    Notes
    -----
    A subscriber runs on the thread that emitted the event, which can be the
    event loop or a worker thread. It has to return quickly and has to hand
    work to its own loop or thread if it needs to. A subscriber that raises is
    reported and does not stop the session or the other subscribers.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[_Subscription] = []
        # A failure is reported through the log, which a subscriber may itself
        # be listening to. This stops that from going round in circles.
        self._reporting = threading.local()

    def subscribe(self, callback: Callable[[Event], None]) -> Callable[[], None]:
        """Start sending events to ``callback``.

        Parameters
        ----------
        callback : Callable
            Called with each event.

        Returns
        -------
        Callable
            Call it to stop. Calling it twice is harmless.
        """
        subscription = _Subscription(callback)
        with self._lock:
            self._subscribers.append(subscription)

        def unsubscribe() -> None:
            with self._lock:
                if subscription in self._subscribers:
                    self._subscribers.remove(subscription)

        return unsubscribe

    def emit(self, event: Event) -> None:
        """Send ``event`` to every subscriber.

        Parameters
        ----------
        event : Event
            What happened.
        """
        with self._lock:
            subscribers = tuple(self._subscribers)
        for subscription in subscribers:
            try:
                subscription.callback(event)
            except Exception as e:  # noqa: BLE001 - a display must never break the session
                if getattr(self._reporting, "on", False):
                    continue
                self._reporting.on = True
                try:
                    warn(f"[events] a subscriber failed on {type(event).__name__}: {e!r}")
                finally:
                    self._reporting.on = False


class EventQueue:
    """Collects the events of a bus for a consumer that runs at its own pace.

    Parameters
    ----------
    bus : EventBus
        The bus to collect from.
    max_droppable : int, optional
        How many ``MicLevel``, ``OutputLevel``, ``ReplyHeard``, ``Interim`` and ``LogLine`` events to keep while the consumer
        is behind. The oldest go first. Every other event is always kept.
    wake : Callable or None, optional
        Called after each event is added, from the thread that emitted it, so it
        may only call thread-safe things. Use it to wake an event loop, for example
        ``loop.call_soon_threadsafe``, or to post a message to a UI.

    Attributes
    ----------
    dropped : int
        How many events were dropped so far.
    """

    def __init__(
        self,
        bus: EventBus,
        *,
        max_droppable: int = 256,
        wake: Callable[[], None] | None = None,
    ) -> None:
        self._items: deque[Event] = deque()
        self._droppable = 0
        self._max_droppable = max(1, max_droppable)
        self._wake = wake
        self._lock = threading.Lock()
        self._closed = False
        self.dropped: int = 0
        self._unsubscribe = bus.subscribe(self._put)

    def _put(self, event: Event) -> None:
        with self._lock:
            if self._closed:
                return
            self._items.append(event)
            if isinstance(event, _DROPPABLE):
                self._droppable += 1
                if self._droppable > self._max_droppable:
                    self._drop_oldest_droppable()
        if self._wake is not None:
            self._wake()

    def _drop_oldest_droppable(self) -> None:
        for index, item in enumerate(self._items):
            if isinstance(item, _DROPPABLE):
                del self._items[index]
                self._droppable -= 1
                self.dropped += 1
                return

    def drain(self) -> list[Event]:
        """Take every event waiting, without blocking.

        Returns
        -------
        list of Event
            The events, oldest first. Empty when there are none.
        """
        with self._lock:
            events = list(self._items)
            self._items.clear()
            self._droppable = 0
            return events

    def close(self) -> None:
        """Stop collecting."""
        self._unsubscribe()
        with self._lock:
            self._closed = True


EVENTS = EventBus()


def notice(text: str) -> None:
    """Report a status line as a ``Notice``.

    Parameters
    ----------
    text : str
        The line, such as ``[llm 429, retrying in 4s]``. The console display
        indents it by two spaces.
    """
    EVENTS.emit(Notice(text.strip()))


def dropped(reason: DropReason, text: str = "") -> None:
    """Log one line and announce a ``Dropped`` event for speech that is not answered.

    Parameters
    ----------
    reason : {"backchannel", "filler", "hallucination", "repeat", "nonuser", "not_done"}
        Why it is not answered.
    text : str, optional
        The words, when there were any. Only their length is logged.
    """
    chars = len(text.strip())
    debug("turn.dropped {} ({} chars)", reason, chars)
    EVENTS.emit(Dropped(reason, chars))
