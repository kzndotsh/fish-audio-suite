"""Fish Audio's realtime speech to text: it streams, and decides when a turn is over.

``transcribe-stream-2`` takes raw audio as it is spoken and sends back drafts of
the words so far, then one ``committed`` message when it judges the speaker has finished. It
works on the Fish key. This module is the protocol and the
connection; it knows nothing about the microphone or the session, so it is tested against a
fake connection.

Every message in both directions is one binary frame holding one MessagePack map. Fish
rejects text frames and JSON. ``websockets`` is imported when a connection is opened, so the
voice package imports without the ``fish-realtime`` extra.

A session keeps one connection across turns (``FishRealtimeSession``): the connection is
opened when the first turn's speech starts, told the conversation so far, and lent to each
turn after it. Between turns only keepalives and new lines of the conversation are sent, never
audio, and it closes after ``SttTune.idle_s`` without a turn, since an open connection is
billed. A turn that ends any way but with Fish committing it closes the connection, so nothing
Fish says about it can reach the next turn; the next turn opens a new one, told the
conversation again.

With ``FISH_VOICE_BARGE_JUDGE=fish`` the same connection also hears the mic while a reply
plays (``FishRealtimeSession.judge``): Fish is told the reply is playing (``agent_speaking``),
and its ``user_backchannel`` and ``user_turn_taken`` messages say whether speech over the reply
was an acknowledgement or an interruption.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import re
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import replace
from typing import Any, Final

import ormsgpack

from fish_audio_suite_kit import MS_PER_S
from fish_audio_suite_voice.asr.turn_stream import (
    BargeJudge,
    BargeVerdict,
    ContextLine,
    ContextSource,
    EagerTurnEnd,
    Recogniser,
    RecogniserSettings,
    SocketStream,
    StreamError,
    StreamWarning,
    SttStreamError,
    TurnDropped,
    TurnEnded,
    TurnMessage,
    TurnResumed,
    TurnStarted,
    TurnStream,
    TurnUpdate,
    is_closed,
    split_sound_tags,
    websockets_connect,
)
from fish_audio_suite_voice.capture.pcm import BYTES_PER_S, FRAME_MS, SAMPLE_RATE
from fish_audio_suite_voice.logutil.debug import debug, trace, warn
from fish_audio_suite_voice.session.cancel import reap
from fish_audio_suite_voice.session.events import dropped

__all__ = [
    "FISH_REALTIME",
    "FishRealtimeSession",
    "FishRealtimeStream",
    "parse_realtime_message",
    "realtime_config",
    "realtime_url",
    "unsaid_lines",
]

_EXTRA: Final = "fish-realtime"
_MODEL: Final = "transcribe-stream-2"
_PATH: Final = "/v1/asr/realtime"
# Fish ends a finished sentence 0.8 to 1.1 s after the speech does, and about 2.2 s after a
# speaker who trails off mid-sentence. The local silence limit has to outlast both, or it ends
# every turn first and Fish's own judgment is never used. A turn starts as soon as Fish ends
# one, so the limit costs nothing when Fish ends it first. Measured on transcribe-stream-2,
# 2026-12-02.
_SILENCE_FLOOR_S: Final = 3
# Fish's ``reason`` on a turn it commits only because it ran long: about 52 s of speech on
# transcribe-stream-2, measured 2026-12-02. It opens the next turn at once for the rest, so
# the two are joined into one, as the speaker meant them.
_SPLIT_REASON: Final = "max_turn_duration"
# Fish's ``reason`` on a committed turn, as the trigger names the session logs.
_TRIGGERS: Final = {"finalize": "manual", "audio_done": "manual", "silence_timeout": "timeout"}
# Fish's limits on what it is told of the conversation: lines at once (in the settings or one
# ``context_add``), and characters a line.
_CONTEXT_LINES: Final = 32
_CONTEXT_CHARS: Final = 2000
# The language codes transcribe-stream-2 takes as a hint. Fish closes the session on any other,
# so a hint outside them is left out and Fish detects the language.
_HINT_CODES: Final = frozenset(
    {
        "ar", "as", "az", "bn", "bs", "cs", "da", "de", "el", "en", "es", "fa", "fr", "gu", "he",
        "hi", "hr", "hy", "id", "it", "ja", "jv", "kk", "kn", "ko", "lv", "ml", "mr", "ms", "ne",
        "nl", "or", "pa", "pl", "ps", "pt", "ro", "ru", "sk", "sr", "sw", "ta", "te", "th", "tl",
        "tr", "uk", "ur", "uz", "vi", "yue", "zh",
    }
)  # fmt: skip
# Splits a language tag (``en-US``, ``zh_CN``) from its region. The primary subtag is checked
# against the codes above, not kit's two-letter ``asr_language_hint``, so ``yue`` gets through.
_SUBTAG_RE: Final = re.compile(r"[-_]")
# Fish closes a session after 30 s without a message from the client.
_KEEPALIVE_S: Final = 10.0
# Fish ends a session at 10,800 s (3 hours). One older than this is replaced before a turn,
# not during it, so a long turn near the limit still has room to finish.
_MAX_AGE_S: Final = 10500.0
# The longest the end of a reply waits to tell Fish it is over. A send that takes longer
# means the connection is stuck, so it is closed and the next turn opens a new one.
_END_REPLY_WAIT_S: Final = 2.0
# How far from where the gate counts the speech that tripped it Fish may say a turn started
# and still mean that speech: the two hear the start a few frames apart. Before it the window
# is short, since Fish cannot end a turn and start another that close together.
_MATCH_SLACK_MS: Final = 300.0
_MATCH_BEFORE_MS: Final = 150.0
# Fish's messages about speech over a reply, as what they mean.
_VERDICTS: Final[dict[str, BargeVerdict]] = {
    "user_turn_taken": "turn",
    "user_backchannel": "backchannel",
}


def realtime_url(fish_base: str) -> str:
    """Return the realtime socket's address for a Fish API base.

    Parameters
    ----------
    fish_base : str
        The REST base, such as ``https://api.fish.audio``.

    Returns
    -------
    str
        The WebSocket address: ``wss`` for an ``https`` base, ``ws`` for ``http``.

    Examples
    --------
    >>> realtime_url("https://api.fish.audio/")
    'wss://api.fish.audio/v1/asr/realtime'
    >>> realtime_url("http://127.0.0.1:8080")
    'ws://127.0.0.1:8080/v1/asr/realtime'
    """
    scheme, _, rest = fish_base.strip().rstrip("/").partition("://")
    return f"{'ws' if scheme == 'http' else 'wss'}://{rest}{_PATH}"


def realtime_config(
    *,
    sample_rate: int,
    eager: bool = False,
    history: Sequence[ContextLine] = (),
    terms: Sequence[str] = (),
    sound_tags: bool = False,
    language: str = "",
) -> dict[str, object]:
    """Build the first message of a session, for 16-bit mono PCM.

    Parameters
    ----------
    sample_rate : int
        Samples a second of the audio that will be sent.
    eager : bool, optional
        Ask Fish to say when a turn is probably over, before it is sure.
    history : Sequence of ContextLine, optional
        The conversation so far. Only the last 32 lines go, each cut to its last 2,000
        characters, as Fish allows.
    terms : Sequence of str, optional
        Words to listen out for, already held to Fish's limits by ``SttTune``.
    sound_tags : bool, optional
        Have Fish mark sounds in the text (``[laughter]``, ``[sighs]``), for
        ``FISH_VOICE_HEAR_TONE``. Off, Fish leaves them out.
    language : str, optional
        The language to expect (``FISH_ASR_LANGUAGE``), such as ``en`` or ``en-US``. Sent as
        ``language_hints`` when Fish takes it, so accented speech is heard in that language.
        Empty, or one Fish does not take, leaves Fish to detect the language.

    Returns
    -------
    dict
        The ``config`` message. Fish ends the turn itself (``auto``), sends drafts, and leaves
        out speaker labels and sound tags, which one person talking to the app does not need.
        It transcribes only that person (``primary_speaker``), leaving out a TV or another
        voice in the room. ``transcribe-stream-1`` refuses that field.
        ``language_hints`` is there only for a language Fish takes, and ``context`` only when
        there is history or terms. Fish closes the session on any field it does not know, so
        nothing else is sent.
    """
    config: dict[str, object] = {
        "type": "config",
        "audio": {"format": "pcm_s16le", "sample_rate": sample_rate, "channels": 1},
        "turn_detection": {"mode": "auto", "eager": eager},
        "results": {
            "drafts": True,
            "diarize": False,
            "tag_audio_events": sound_tags,
            "primary_speaker": True,
        },
    }
    if (hint := _SUBTAG_RE.split(language.strip().lower(), maxsplit=1)[0]) in _HINT_CODES:
        config["language_hints"] = [hint]
    context: dict[str, object] = {}
    if history:
        context["history"] = _context_items(history[-_CONTEXT_LINES:])
    if terms:
        context["terms"] = list(terms)
    if context:
        config["context"] = context
    return config


def _context_items(lines: Iterable[ContextLine]) -> list[dict[str, str]]:
    """Write lines as Fish's context items, each cut to the last characters Fish takes."""
    return [{"role": line.role, "text": line.text[-_CONTEXT_CHARS:]} for line in lines]


def unsaid_lines(
    told: Sequence[ContextLine], heard: Sequence[ContextLine], wanted: Sequence[ContextLine]
) -> list[ContextLine] | None:
    """Say which lines of the conversation Fish has not been told yet.

    Parameters
    ----------
    told : Sequence of ContextLine
        The conversation as Fish was last told it: the history it was opened with and the
        lines added since.
    heard : Sequence of ContextLine
        User turns Fish committed, which it adds to what it knows itself, that ``told`` does
        not hold yet.
    wanted : Sequence of ContextLine
        The conversation as it stands.

    Returns
    -------
    list of ContextLine or None
        The lines to send: the new lines of ``wanted`` less the user lines Fish heard itself.
        None when what Fish knows is not all in the conversation: ``told`` no longer leads up
        to ``wanted`` (an edit, a delete or a new chat), or a line Fish heard is not in it (a
        chat switched or a turn deleted before the next sync, or a line the chat skipped,
        such as an "mm-hmm"). Fish then has to be told again from the start. A user line
        may be several turns Fish heard, joined in order, as when a turn that trailed off was
        held open for the rest. While a conversation Fish was told has no new line, the turns
        Fish heard are not judged yet: they may still be joined into the line being heard.

    Examples
    --------
    >>> user, bot = ContextLine("user", "hi"), ContextLine("assistant", "hello")
    >>> unsaid_lines([], [user], [user, bot])
    [ContextLine(role='assistant', text='hello')]
    >>> unsaid_lines([user], [], [ContextLine("user", "edited")]) is None
    True
    >>> unsaid_lines([bot], [user], [bot])
    []
    >>> held = [ContextLine("user", "I mean..."), ContextLine("user", "it works.")]
    >>> unsaid_lines([], held, [ContextLine("user", "I mean... it works.")])
    []
    """
    if list(wanted[: len(told)]) != list(told):
        return None
    if told and len(wanted) == len(told):
        return []
    left = list(heard)
    # In order: each user line takes the turns Fish heard that make it up out of ``left``.
    unsaid = [
        line
        for line in wanted[len(told) :]
        if not (line.role == "user" and _take_heard(left, line.text))
    ]
    return None if left else unsaid


def _take_heard(left: list[ContextLine], text: str) -> bool:
    """Remove the turns Fish heard that make up ``text``, alone or joined in order."""
    want = " ".join(text.split())
    for start in range(len(left)):
        joined = ""
        for end in range(start, len(left)):
            joined = f"{joined} {left[end].text}".strip()
            said = " ".join(joined.split())
            if said == want:
                del left[start : end + 1]
                return True
            if not want.startswith(said):
                break
    return False


def _committed(message: dict[str, Any]) -> TurnMessage:
    # A missing user_turn means the user's. Noise, another voice and a listener's "mm-hmm"
    # are committed too, marked as not the user's turn.
    if message.get("user_turn") is False:
        return TurnDropped(nonuser=True, text=str(message.get("text") or ""))
    reason = str(message.get("reason") or "eot")
    return TurnEnded(str(message.get("text") or ""), 1.0, _TRIGGERS.get(reason, "model"))


def parse_realtime_message(raw: str | bytes) -> TurnMessage | None:
    """Read one message from Fish's realtime socket.

    Parameters
    ----------
    raw : str or bytes
        A frame from the connection. Fish sends binary MessagePack only.

    Returns
    -------
    TurnStarted or TurnUpdate or TurnEnded or EagerTurnEnd or TurnResumed or TurnDropped \
    or StreamError or StreamWarning or None
        What the message says, or None for one that needs no action: the greeting, progress,
        a text frame, malformed MessagePack or anything new.

    Examples
    --------
    >>> import ormsgpack
    >>> parse_realtime_message(ormsgpack.packb({"type": "committed", "text": "hi", "reason": "eot"}))
    TurnEnded(text='hi', confidence=1.0, trigger='model')
    >>> parse_realtime_message(ormsgpack.packb({"type": "session_started"})) is None
    True
    """
    message = _unpack(raw)
    return None if message is None else _turn_message(message)


def _unpack(raw: str | bytes) -> dict[str, Any] | None:
    """Read one frame into its map, or None for a text frame or one that is not a map."""
    if isinstance(raw, str):
        return None
    try:
        message = ormsgpack.unpackb(raw)
    except ormsgpack.MsgpackDecodeError:
        return None
    return message if isinstance(message, dict) else None


def _trace_received(message: dict[str, Any], *, floor: int, open_turn: bool) -> None:
    """Trace what Fish sent, without the words, so a silent stretch shows whose silence it was."""
    detail = {
        key: message[key]
        for key in ("turn_index", "audio_ms", "audio_end_ms", "reason", "code")
        if key in message
    }
    if isinstance(error := message.get("error") or message.get("message"), str):
        detail["error"] = error[:120]
    words = len(str(message.get("text") or "").split())
    trace(
        "stt.recv {} {} words={} floor={} open={}",
        message.get("type"),
        detail,
        words,
        floor,
        open_turn,
    )


def _turn_message(message: dict[str, Any]) -> TurnMessage | None:
    """Read one of Fish's messages into what it means for the turn."""
    text = str(message.get("text") or "")
    match message.get("type"):
        case "speech_start":
            return TurnStarted("")
        case "draft":
            return TurnUpdate(text)
        case "eager_end_of_turn":
            return EagerTurnEnd(text)
        case "turn_resumed":
            return TurnResumed()
        case "committed":
            return _committed(message)
        case "session_done":
            # Reached only when no turn was committed first: there was nothing to end.
            return TurnDropped()
        case "error":
            kind = str(message.get("error_type") or message.get("code") or "")
            said = str(message.get("message") or "")
            if message.get("recoverable"):
                return StreamWarning(kind, said)
            return StreamError(kind, said)
        case _:
            return None


def _join(carried: str, text: str) -> str:
    return f"{carried} {text}".strip() if carried and text else carried or text


def _splits(message: dict[str, Any]) -> bool:
    """Whether Fish committed a user turn only because it ran long."""
    return (
        message.get("type") == "committed"
        and message.get("reason") == _SPLIT_REASON
        and message.get("user_turn") is not False
    )


class _Stitch:
    """Joins the turns Fish splits at its length limit back into one."""

    def __init__(self) -> None:
        self.carried = ""  # the words of the split-off turns, not yet ended

    def heard(self, text: str) -> str:
        """Return the whole turn a commit of ``text`` ends."""
        return _join(self.carried, text)

    def take(self, message: dict[str, Any]) -> TurnMessage | None:
        """Read one of Fish's messages, with the words carried from a split put first."""
        if _splits(message):
            self.carried = _join(self.carried, str(message.get("text") or "").strip())
            debug("stt.split Fish ended a long turn at its limit, the next one carries on")
            return TurnUpdate(self.carried)
        turn = _turn_message(message)
        carried = self.carried
        if not carried:
            return turn
        match turn:
            case TurnStarted(text=text) | TurnUpdate(text=text) | EagerTurnEnd(text=text):
                return replace(turn, text=_join(carried, text))
            case TurnEnded(text=text):
                self.carried = ""
                return replace(turn, text=_join(carried, text))
            case TurnDropped(nonuser=nonuser, text=text):
                # What came after the split was not the user's, or there was none: the turn
                # is the words before it.
                if nonuser:
                    dropped("nonuser", text)
                self.carried = ""
                return TurnEnded(carried, 1.0, "model")
            case _:
                return turn


async def _websockets_connect(url: str, *, key: str) -> Any:
    """Open a real connection to Fish, with the key and the model as headers."""
    return await websockets_connect(
        url,
        {"Authorization": f"Bearer {key}", "model": _MODEL},
        service="Fish realtime speech to text",
        extra=_EXTRA,
    )


class FishRealtimeStream(SocketStream):
    """One realtime session: send audio up, read turn messages back.

    Parameters
    ----------
    url : str
        From ``realtime_url``.
    key : str
        The Fish API key. Sent as a header, never in the address.
    sample_rate : int
        Samples a second of the audio that will be sent.
    eager : bool, optional
        Ask for the early end of turn.
    sound_tags : bool, optional
        Have Fish mark sounds in the text (``[laughter]``).
    language : str, optional
        The language to expect, as ``realtime_config`` takes it.
    connect : Callable, optional
        Opens the connection, given ``(url, key=...)``. A fake in tests.

    Notes
    -----
    Closing ends the session and its billing.
    """

    def __init__(
        self,
        url: str,
        key: str,
        *,
        sample_rate: int,
        eager: bool = False,
        sound_tags: bool = False,
        language: str = "",
        connect: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        stitch = _Stitch()  # a session carries one turn here
        super().__init__(
            url,
            key,
            connect=connect or _websockets_connect,
            parse=lambda raw: None if (message := _unpack(raw)) is None else stitch.take(message),
            goodbye=ormsgpack.packb({"type": "audio_done"}),
        )
        self._config = realtime_config(
            sample_rate=sample_rate, eager=eager, sound_tags=sound_tags, language=language
        )

    async def _send(self, message: dict[str, object]) -> None:
        if self._socket is not None:
            await self._socket.send(ormsgpack.packb(message))

    async def open(self) -> None:
        """Connect and send the settings. Raises ``SttStreamError`` when Fish says no.

        Audio may follow at once: Fish keeps what arrives before it confirms the settings.
        """
        await super().open()
        await self._send(self._config)

    async def send_audio(self, pcm: bytes) -> None:
        """Send audio.

        Parameters
        ----------
        pcm : bytes
            16-bit mono samples. Empty bytes are skipped.
        """
        if pcm:
            await self._send({"type": "audio", "data": pcm})

    async def force_end_turn(self) -> None:
        """Say the audio is over, so Fish commits the open turn, or reports that there is none.

        ``finalize`` would be ignored with no turn open, and the caller would wait for an
        answer that never comes. A session carries one turn here, so ending it loses nothing.
        """
        await self._send({"type": "audio_done"})


class FishRealtimeSession:
    """One realtime connection kept open across turns, and told the conversation.

    Parameters
    ----------
    url : str
        From ``realtime_url``.
    key : str
        The Fish API key. Sent as a header, never in the address.
    context : ContextSource
        Returns the conversation so far. Read when the connection opens, and before each
        turn after that, to tell Fish the lines it has not heard.
    sample_rate : int
        Samples a second of the audio that will be sent.
    eager : bool, optional
        Ask for the early end of turn.
    terms : Sequence of str, optional
        Words to listen out for.
    idle_s : int, optional
        Seconds without a turn after which the connection is closed. 0 closes it when each
        turn ends.
    sound_tags : bool, optional
        Have Fish mark sounds in the text (``[laughter]``).
    language : str, optional
        The language to expect, as ``realtime_config`` takes it.
    connect : Callable, optional
        Opens the connection, given ``(url, key=...)``. A fake in tests.
    clock : Callable, optional
        Seconds from some fixed point. A fake in tests.

    Notes
    -----
    Everything runs on the event loop that opens the first turn. A reader task drains the
    connection the whole time it is open, so its keepalive answers are never held up, and
    hands each message to the turn that is open, or drops it when none is.
    """

    def __init__(
        self,
        url: str,
        key: str,
        *,
        context: ContextSource,
        sample_rate: int,
        eager: bool = False,
        terms: Sequence[str] = (),
        idle_s: int = 0,
        sound_tags: bool = False,
        language: str = "",
        connect: Callable[..., Awaitable[Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._url = url
        self._key = key
        self._sound_tags = sound_tags
        self._language = language
        self._context = context
        self._sample_rate = sample_rate
        self._eager = eager
        self._terms = tuple(terms)
        self._idle_s = idle_s
        self._connect_fn = connect or _websockets_connect
        self._clock = clock
        self._socket: Any = None
        self._tasks: list[asyncio.Task[None]] = []
        self._told: list[ContextLine] = []  # the conversation as Fish was last told it
        self._heard: list[ContextLine] = []  # user turns Fish committed, not in _told yet
        # Turns Fish committed while no turn was open, such as words said over a reply that
        # never tripped barge-in, kept for the next listen to take.
        self._unread: list[str] = []
        self._inbox: asyncio.Queue[TurnMessage | None] | None = None  # the open turn's
        self._busy = False  # a turn is open, or opening
        self._opened_at = 0.0
        self._last_turn = 0.0
        self._seen = -1  # the highest turn index Fish has named
        self._committed = -1  # the highest turn index Fish has committed
        self._floor = 0  # the lowest turn index the open turn takes
        self._stitch = _Stitch()  # the open turn's words before Fish split it
        self._judging = False  # a reply is playing and Fish has been told
        self._verdict_lock = threading.Lock()  # the barge-in thread takes the verdicts
        # When each verdict arrived, what it was, and the turn of Fish's it was about.
        self._verdicts: list[tuple[float, BargeVerdict, int | None]] = []
        # Where in the audio each of Fish's turns started, and ended, while a reply played.
        self._starts: list[tuple[int, float]] = []
        self._ends: dict[int, float] = {}
        # When each of Fish's drafts of speech over the reply arrived, and its words.
        self._drafts: list[tuple[float, str]] = []
        self._audio_bytes = 0  # audio sent on this connection, which Fish's times count from

    def turn(self) -> TurnStream:
        """Return the next turn's stream.

        Returns
        -------
        TurnStream
            ``open`` connects, or reuses the connection and tells Fish the new lines. ``close``
            keeps the connection for the next turn when Fish committed this one, and closes it
            otherwise.
        """
        return _SessionTurn(self)

    def take_unread(self) -> str:
        """Return and forget the words of turns Fish committed while no turn was open.

        Returns
        -------
        str
            The words, oldest first and joined by spaces, or empty. Speech said over a reply
            that never tripped barge-in ends up here, and so does speech that went on past
            the reply's end before a listen opened.
        """
        words, self._unread = " ".join(self._unread), []
        return words

    def judge(self) -> BargeJudge:
        """Return a judge for one reply, on this connection.

        Returns
        -------
        BargeJudge
            Bound to the running event loop, which every other use of the session is on.
        """
        return _ReplyJudge(self, asyncio.get_running_loop())

    async def close(self) -> None:
        """End the session and its billing. Safe to call twice, or when it never opened."""
        await self._drop("the session ended")

    async def _ready(self) -> None:
        """Have a connection told the conversation, reusing the open one when it can be.

        Marks the session busy, so it is not closed as idle, and leaves it so on success.
        """
        self._busy = True
        try:
            if self._socket is not None:
                await self._reuse()
            if self._socket is None:
                await self._open()
        except BaseException:
            self._busy = False
            await self._drop("it could not be opened")
            raise

    @property
    def turn_heard(self) -> bool:
        """Whether Fish has opened a turn since the open turn began."""
        return self._seen >= self._floor

    @property
    def carried(self) -> str:
        """The open turn's words before Fish split it at its length limit, or empty."""
        return self._stitch.carried

    @property
    def turn_settled(self) -> bool:
        """Whether Fish has committed a turn since the open turn began. Read as it arrives."""
        return self._committed >= self._floor

    @property
    def audio_bytes(self) -> int:
        """Bytes of audio sent on this connection: Fish's ``audio_ms`` counts from its start."""
        return self._audio_bytes

    @property
    def connected(self) -> bool:
        """Whether a connection is open. Safe to read from any thread."""
        return self._socket is not None

    async def begin_turn(self) -> asyncio.Queue[TurnMessage | None]:
        """Have a connection ready for a turn, and return the queue its messages go to.

        Returns
        -------
        asyncio.Queue
            Gets each of Fish's messages about the turn, then None when the connection closes.

        Raises
        ------
        SttStreamError
            When Fish cannot be reached or refuses the connection.
        """
        await self._ready()
        # Anything Fish still says about a turn before this one is not this turn's.
        self._floor = self._seen + 1
        self._stitch = _Stitch()
        self._inbox = asyncio.Queue()
        return self._inbox

    async def _reuse(self) -> None:
        """Tell an open connection the new lines, or close it when it cannot be reused."""
        if self._clock() - self._opened_at >= _MAX_AGE_S:
            await self._drop("it is near Fish's three-hour session limit")
            return
        if self._seen > self._committed:
            # Audio sent after the last turn ended opened another, which nobody reads.
            await self._drop("Fish has a turn open that no one is reading")
            return
        wanted = list(self._context())
        unsaid = unsaid_lines(self._told, self._heard, wanted)
        if unsaid is None:
            await self._drop("the conversation changed under it")
            return
        if self._told and len(wanted) == len(self._told):
            return  # nothing new: the turns Fish heard may still join the line being heard
        self._heard = []
        for start in range(0, len(unsaid), _CONTEXT_LINES):
            batch = unsaid[start : start + _CONTEXT_LINES]
            await self.send({"type": "context_add", "items": _context_items(batch)})
        self._told = wanted
        if unsaid:
            debug("stt.context told Fish {} new line(s)", len(unsaid))

    async def _open(self) -> None:
        """Connect, send the settings with the conversation so far, and start reading."""
        lines = list(self._context())
        await self._drop("a new one replaces it")  # the tasks of one Fish closed
        began = time.perf_counter()
        socket = await self._connect_fn(self._url, key=self._key)
        connected = time.perf_counter()
        self._socket = socket
        self._told = lines
        self._heard = []
        self._opened_at = self._clock()
        self._seen = self._committed = -1
        self._audio_bytes = 0
        await self.send(
            realtime_config(
                sample_rate=self._sample_rate,
                eager=self._eager,
                history=lines,
                terms=self._terms,
                sound_tags=self._sound_tags,
                language=self._language,
            )
        )
        self._tasks = [
            asyncio.create_task(self._read(socket)),
            asyncio.create_task(self._keep_alive(socket)),
        ]
        debug(
            "stt.session opened in {:.0f}ms (connect {:.0f}ms, settings {:.0f}ms),"
            " told {} line(s) and {} term(s)",
            (time.perf_counter() - began) * 1000,
            (connected - began) * 1000,
            (time.perf_counter() - connected) * 1000,
            len(lines),
            len(self._terms),
        )

    async def begin_reply(self) -> None:
        """Tell Fish a reply is playing, connecting first if needed.

        Raises
        ------
        SttStreamError
            When Fish cannot be reached or refuses the connection.
        """
        await self._ready()
        with self._verdict_lock:
            self._verdicts.clear()
            self._starts.clear()
            self._ends.clear()
            self._drafts.clear()
        self._judging = True
        await self.send({"type": "agent_speaking", "speaking": True})

    async def end_reply(self) -> None:
        """Tell Fish the reply is over, and let the connection go idle.

        Never waits more than ``_END_REPLY_WAIT_S`` on Fish: the next listen waits for this.
        """
        judging, self._judging = self._judging, False
        self._busy = False
        self._last_turn = self._clock()
        if judging:
            try:
                await asyncio.wait_for(
                    self.send({"type": "agent_speaking", "speaking": False}), _END_REPLY_WAIT_S
                )
            except TimeoutError:
                await self._drop("Fish stopped taking messages")
            except Exception as exc:  # noqa: BLE001 - the reply is over; the next turn reconnects
                await self._drop(f"telling Fish the reply ended failed: {exc}")
        if self._idle_s == 0:
            await self._drop("FISH_VOICE_STT_IDLE is 0")

    def take_verdict(
        self, within_s: float, speech_from_ms: float | None = None
    ) -> BargeVerdict | None:
        """Return and forget what Fish said about speech over the reply lately.

        Parameters
        ----------
        within_s : float
            How far back a verdict still counts, in seconds.
        speech_from_ms : float or None, optional
            Where in the connection's audio the speech being judged starts. An acknowledgement
            counts only when it is about the turn of Fish's that started there: the last one to
            start between ``_MATCH_BEFORE_MS`` before it and ``_MATCH_SLACK_MS`` after it, and
            not already ended before it. With no such turn (Fish may not have said yet that the
            speech started a turn), or one about another turn, it is about other speech and does
            not count. None counts every one.

        Returns
        -------
        {"turn", "backchannel"} or None
            ``"turn"`` when Fish said the user took the turn in that time, even after an
            acknowledgement, else ``"backchannel"`` when it heard one of this speech, else
            None. Safe from any thread.
        """
        now = self._clock()

        with self._verdict_lock:
            judged = None
            if speech_from_ms is not None:
                lo, hi = speech_from_ms - _MATCH_BEFORE_MS, speech_from_ms + _MATCH_SLACK_MS
                started = [
                    n
                    for n, at in self._starts
                    if lo <= at <= hi and self._ends.get(n, math.inf) > speech_from_ms
                ]
                judged = max(started, default=None)

            def counts(verdict: BargeVerdict, turn: int | None) -> bool:
                if verdict == "turn" or speech_from_ms is None:
                    return True  # stopping the reply is never wrong
                return judged is not None and turn == judged

            recent: list[BargeVerdict] = []
            for at, verdict, turn in self._verdicts:
                if now - at > within_s:
                    continue
                if counts(verdict, turn):
                    recent.append(verdict)
                else:
                    debug(
                        "stt.judge {} of turn {} does not count: the speech starts at {:.0f} ms "
                        "and Fish's turns started at {}",
                        verdict,
                        turn,
                        speech_from_ms,
                        [(n, round(at_ms)) for n, at_ms in self._starts[-4:]],
                    )
            self._verdicts.clear()
        if "turn" in recent:
            return "turn"
        return recent[-1] if recent else None

    def drafted_words(self, within_s: float) -> str:
        """Return Fish's latest draft of speech over the reply from the last ``within_s`` seconds.

        Parameters
        ----------
        within_s : float
            How far back a draft still counts, in seconds.

        Returns
        -------
        str
            The draft's words, or ``""`` when Fish sent none in that time. Safe from any
            thread.
        """
        now = self._clock()
        with self._verdict_lock:
            recent = [said for at, said in self._drafts if now - at <= within_s]
            self._drafts = [(at, said) for at, said in self._drafts if now - at <= within_s]
        return recent[-1] if recent else ""

    async def end_turn(self, *, committed: bool) -> None:
        """End the open turn, keeping the connection only when Fish committed it.

        Parameters
        ----------
        committed : bool
            Whether Fish committed the turn. When it did not, it may still say something about
            it, which must not reach the next turn, so the connection is closed.
        """
        self._busy = False
        self._inbox = None
        self._stitch = _Stitch()
        self._last_turn = self._clock()
        if not committed:
            await self._drop("the turn ended before Fish committed it")
        elif self._idle_s == 0:
            await self._drop("FISH_VOICE_STT_IDLE is 0")

    async def send(self, message: dict[str, object]) -> None:
        """Send one message, or nothing when the connection is closed.

        Parameters
        ----------
        message : dict
            Packed as MessagePack.
        """
        socket = self._socket
        if socket is None:
            return
        try:
            await socket.send(ormsgpack.packb(message))
        except Exception as exc:
            if not is_closed(exc):
                raise
            # The reader sees the same close and ends the turn.
            return
        if message.get("type") == "audio" and isinstance(data := message.get("data"), bytes):
            self._audio_bytes += len(data)

    async def _read(self, socket: Any) -> None:
        try:
            async for raw in socket:
                message = _unpack(raw)
                if message is None:
                    trace("stt.recv a frame that is not a msgpack map ({} long)", len(raw))
                    continue
                index = message.get("turn_index")
                inbox = self._inbox
                stale = isinstance(index, int) and index < self._floor
                _trace_received(message, floor=self._floor, open_turn=inbox is not None)
                self._note(message, open_turn=inbox is not None and not stale, unread=inbox is None)
                if inbox is None or stale:
                    if _turn_message(message) is not None:
                        trace("stt.stale {} for no open turn", message.get("type"))
                    continue
                if (turn_message := self._stitch.take(message)) is not None:
                    inbox.put_nowait(turn_message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a background task: the turn hears the end
            if not is_closed(exc):
                warn(f"[stt] reading Fish failed: {exc}")
        if self._socket is socket:
            # Fish closed it: the open turn hears the end, and the next turn opens a new one.
            debug("stt.session closed by Fish")
            self._socket = None
            with contextlib.suppress(Exception):
                await socket.close()
        if self._inbox is not None:
            self._inbox.put_nowait(None)

    def _note(self, message: dict[str, Any], *, open_turn: bool, unread: bool = False) -> None:
        """Keep count of Fish's turns, and of the user turns it adds to what it knows.

        ``unread`` says no turn is open to read the message: a new turn Fish commits then is
        kept for the next listen.
        """
        index = message.get("turn_index")
        if isinstance(index, int):
            self._seen = max(self._seen, index)
        kind = message.get("type")
        turn = index if isinstance(index, int) else None
        if self._judging and (verdict := _VERDICTS.get(str(kind))) is not None:
            debug("stt.judge Fish heard {} over the reply", verdict)
            if verdict == "backchannel":
                # Reported here, not by the barge-in gate, so one Fish heard without the gate
                # tripping is reported too.
                dropped("backchannel")
            with self._verdict_lock:
                self._verdicts.append((self._clock(), verdict, turn))
        if self._judging and kind == "draft" and (said := str(message.get("text") or "").strip()):
            with self._verdict_lock:
                self._drafts.append((self._clock(), said))
        at_ms = message.get("audio_ms")
        started = self._judging and kind == "speech_start"
        if started and turn is not None and isinstance(at_ms, int | float):
            with self._verdict_lock:
                self._starts.append((turn, float(at_ms)))
        end_ms = message.get("audio_end_ms")
        ended = self._judging and kind == "committed"
        if ended and turn is not None and isinstance(end_ms, int | float):
            with self._verdict_lock:
                self._ends[turn] = float(end_ms)
        if kind != "committed":
            return
        fresh = isinstance(index, int) and index > self._committed and index >= self._floor
        if isinstance(index, int):
            self._committed = max(self._committed, index)
        text = str(message.get("text") or "").strip()
        if unread and fresh and message.get("user_turn") is False:
            # A "mm-hm" over the reply was reported as a backchannel when Fish judged it.
            if not (self._judging and message.get("turn_kind") == "backchannel"):
                dropped("nonuser", text)
        elif unread and fresh and text and message.get("user_turn") is not False:
            debug("stt.unread Fish committed {} words with no turn open", len(text.split()))
            self._unread.append(text)
        if open_turn and _splits(message):
            # Fish's next turn carries on the open one, so it is the open turn's too, and
            # what Fish heard is one line once it ends.
            if isinstance(index, int):
                self._floor = index + 1
            return
        whole = self._stitch.heard(text) if open_turn else text
        # The app tells Fish its lines back without sound tags, so they are compared without.
        if message.get("user_turn") is not False and (words := split_sound_tags(whole)[0]):
            self._heard.append(ContextLine("user", words))
        elif open_turn and (carried := split_sound_tags(self._stitch.carried)[0]):
            self._heard.append(ContextLine("user", carried))

    async def _keep_alive(self, socket: Any) -> None:
        while self._socket is socket:
            await asyncio.sleep(_KEEPALIVE_S)
            if self._socket is not socket:
                return
            # With idle_s 0, end_turn and end_reply close the connection, so it is never idle here.
            if not self._busy and self._clock() - self._last_turn >= self._idle_s:
                await self._drop(f"no turn for {self._idle_s} s")
                return
            await self.send({"type": "keepalive"})

    async def _drop(self, why: str) -> None:
        """Close the connection, if one is open, and stop its tasks. Never raises."""
        socket, self._socket = self._socket, None
        tasks, self._tasks = self._tasks, []
        current = asyncio.current_task()
        for task in tasks:
            if task is not current:
                task.cancel()
        await asyncio.gather(*(t for t in tasks if t is not current), return_exceptions=True)
        # The reader may have put its own None already; the turn reads up to the first, and
        # each turn gets a new queue, so a second one is never read.
        if self._inbox is not None:
            self._inbox.put_nowait(None)
        if socket is None:
            return
        debug("stt.session closed: {}", why)
        with contextlib.suppress(Exception):  # it may be closed already, or stuck
            goodbye = ormsgpack.packb({"type": "audio_done"})
            await asyncio.wait_for(socket.send(goodbye), _END_REPLY_WAIT_S)
        with contextlib.suppress(Exception):
            await socket.close()


class _ReplyJudge:
    """A ``BargeJudge`` for one reply, on a ``FishRealtimeSession``.

    Mic frames from the barge-in thread are queued onto the event loop and sent in order by
    one task, so they reach Fish as they were heard.
    """

    def __init__(self, session: FishRealtimeSession, loop: asyncio.AbstractEventLoop) -> None:
        self._session = session
        self._loop = loop
        self._live = threading.Event()  # Fish knows the reply is playing
        self._frames: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._pump: asyncio.Task[None] | None = None
        # Where the heard frames sit in Fish's audio: the gate's frames are counted in bytes
        # heard, those from the first one sent on are Fish's, after the bytes sent before it.
        self._count_lock = threading.Lock()
        self._heard_bytes = 0
        self._first_sent: int | None = None  # bytes heard before the first frame sent
        self._sent_before = 0  # bytes the connection had sent when the reply began

    async def start(self) -> None:
        """Tell Fish the reply is playing. An outage leaves the gate to decide alone."""
        try:
            await self._session.begin_reply()
        except SttStreamError as exc:
            warn(f"[barge-in] Fish cannot judge this reply, the gate decides alone: {exc}")
            return
        self._sent_before = self._session.audio_bytes
        self._pump = asyncio.create_task(self._send_frames())
        self._live.set()

    async def _send_frames(self) -> None:
        try:
            while (frame := await self._frames.get()) is not None:
                await self._session.send({"type": "audio", "data": frame})
        except Exception as exc:  # noqa: BLE001 - a background task: the gate decides on its own
            warn(f"[barge-in] sending the mic to Fish failed, the gate decides alone: {exc}")
            self._live.clear()

    def hear(self, frame: bytes) -> None:
        """Queue one mic frame for Fish. Dropped while Fish does not know the reply plays.

        Parameters
        ----------
        frame : bytes
            16-bit mono samples.
        """
        with self._count_lock:
            heard_before = self._heard_bytes
            self._heard_bytes += len(frame)
            if not self._live.is_set():
                return
            if self._first_sent is None:
                self._first_sent = heard_before
        with contextlib.suppress(RuntimeError):  # the loop closed as the session ended
            self._loop.call_soon_threadsafe(self._frames.put_nowait, frame)

    def take(self, within_s: float) -> BargeVerdict | None:
        """Return and forget Fish's verdict of the last ``within_s`` seconds.

        Parameters
        ----------
        within_s : float
            How long ago, in the frames heard, the speech being judged began. A verdict
            older than that does not count, and an acknowledgement Fish placed before it in
            the audio is about other speech and does not count either.

        Returns
        -------
        {"turn", "backchannel"} or None
            What Fish said, ``"turn"`` when it is not connected, or None when it has said
            nothing about this speech yet.
        """
        if not self._live.is_set() or not self._session.connected:
            return "turn"
        with self._count_lock:
            heard, first_sent = self._heard_bytes, self._first_sent
        if first_sent is None:
            speech_from_ms = math.inf  # nothing sent, so no acknowledgement can be of it
        else:
            speech_heard = heard - within_s * BYTES_PER_S
            sent = self._sent_before + max(0.0, speech_heard - first_sent)
            speech_from_ms = sent * 1000 / BYTES_PER_S
        return self._session.take_verdict(within_s, speech_from_ms)

    def words(self, within_s: float) -> str:
        """Return Fish's latest draft of the speech over the reply in the last ``within_s`` seconds.

        Parameters
        ----------
        within_s : float
            How far back a draft still counts, in seconds.

        Returns
        -------
        str
            Its words, or ``""``.
        """
        return self._session.drafted_words(within_s)

    async def finish(self) -> None:
        """Stop sending the mic and tell Fish the reply is over, without waiting on a stuck send.

        Frames still queued are dropped: once the reply is over Fish has nothing to judge.
        """
        self._live.clear()
        if self._pump is not None:
            self._pump.cancel()
            await reap(self._pump)
            self._pump = None
        await self._session.end_reply()


class _SessionTurn:
    """One turn on a ``FishRealtimeSession``: a ``TurnStream`` that borrows its connection."""

    def __init__(self, session: FishRealtimeSession) -> None:
        self._session = session
        self._inbox: asyncio.Queue[TurnMessage | None] | None = None
        self._committed = False
        self._dropped_here = False  # ended before Fish opened a turn, which it still may
        self._closed = False

    async def open(self) -> None:
        """Have the connection ready. Raises ``SttStreamError`` when Fish says no."""
        self._inbox = await self._session.begin_turn()

    async def send_audio(self, pcm: bytes) -> None:
        """Send audio.

        Parameters
        ----------
        pcm : bytes
            16-bit mono samples. Empty bytes are skipped.
        """
        # Audio after Fish committed the turn would open another that no one reads.
        settled = self._committed or self._session.turn_settled
        if pcm and self._inbox is not None and not self._closed and not settled:
            await self._session.send({"type": "audio", "data": pcm})

    async def force_end_turn(self) -> None:
        """Ask Fish to commit the open turn, or say there is none.

        Fish ignores ``finalize`` when it has no turn open, so a turn it never heard start
        is dropped here at once, instead of being waited on.
        """
        if self._inbox is None or self._closed:
            return
        if not self._session.turn_heard:
            if carried := self._session.carried:
                # Fish split the turn and has not opened the next part: what it has is all.
                # Fish may still open that part, and its words before the split are not in
                # what the session knows it heard, so the connection goes, as for a drop.
                self._dropped_here = True
                self._inbox.put_nowait(TurnEnded(carried, 1.0, "manual"))
                return
            self._dropped_here = True
            self._inbox.put_nowait(TurnDropped())
            return
        await self._session.send({"type": "finalize"})

    async def messages(self) -> AsyncIterator[TurnMessage]:
        """Read this turn's messages until Fish commits it or the connection closes.

        Yields
        ------
        TurnStarted or TurnUpdate or TurnEnded or EagerTurnEnd or TurnResumed or TurnDropped \
        or StreamError or StreamWarning
            What Fish says about this turn, in order.
        """
        inbox = self._inbox
        if inbox is None:
            return
        while (message := await inbox.get()) is not None:
            # A TurnDropped is Fish committing the turn as not the user's (noise, another
            # voice), or none having started: either way Fish has no turn of ours left open.
            if isinstance(message, TurnEnded | TurnDropped):
                self._committed = True
            yield message
            if self._committed:
                return

    async def close(self) -> None:
        """End the turn. Safe to call twice, or on a turn that never opened."""
        if self._closed or self._inbox is None:
            self._closed = True
            return
        self._closed = True
        # A turn dropped here is not settled at Fish: a late speech_start for it would carry
        # the next turn's index, so the connection goes.
        await self._session.end_turn(committed=self._committed and not self._dropped_here)


def _stream(url: str, key: str, settings: RecogniserSettings) -> FishRealtimeStream:
    return FishRealtimeStream(
        url,
        key,
        sample_rate=SAMPLE_RATE,
        eager=settings.stt.eager,
        sound_tags=settings.sound_tags,
        language=settings.language,
    )


def _shared(
    url: str, key: str, settings: RecogniserSettings, context: ContextSource
) -> FishRealtimeSession:
    return FishRealtimeSession(
        url,
        key,
        context=context,
        sample_rate=SAMPLE_RATE,
        eager=settings.stt.eager,
        terms=settings.stt.terms,
        idle_s=settings.stt.idle_s,
        sound_tags=settings.sound_tags,
        language=settings.language,
    )


FISH_REALTIME: Final = Recogniser(
    name="fish-realtime",
    label="Fish",
    extra=_EXTRA,
    key_name="FISH_API_KEY",
    key=lambda settings: settings.fish_key,
    url=lambda settings: realtime_url(settings.fish_base),
    stream=_stream,
    min_silence_frames=_SILENCE_FLOOR_S * MS_PER_S // FRAME_MS,
    shared=_shared,
)
