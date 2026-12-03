"""Where the next turn comes from: the mic, or text typed into a display, and the display's edits."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Final, Protocol

from fish_audio_suite_voice.asr.outcome import HeardLine
from fish_audio_suite_voice.logutil.debug import mark_turn
from fish_audio_suite_voice.session.cancel import StopFlag
from fish_audio_suite_voice.session.commands import ChatCommand
from fish_audio_suite_voice.session.events import EVENTS, Heard
from fish_audio_suite_voice.session.signals import DuplexSession
from fish_audio_suite_voice.session.state import TurnInput

__all__ = [
    "TYPING_HOLD_S",
    "Hear",
    "LiveInput",
    "TurnSource",
]

TYPING_HOLD_S: Final = 1.5
"""How long after the last keystroke the user still counts as typing, in seconds.

Key clicks are loud and pass the voice detector, so while typing no listen starts a turn.
"""

type Hear = Callable[[StopFlag, StopFlag], Awaitable[HeardLine]]
"""Listen for one turn with the mic, given two flags.

The first drops what was heard when set; the second ends the turn and keeps the words heard
so far.
"""


class TurnSource(Protocol):
    """Gives the duplex loop its next turn, however it was made."""

    @property
    def muted(self) -> bool:
        """Whether the user has muted the mic, with its device closed."""
        ...

    @property
    def typing(self) -> bool:
        """Whether the user is typing, so the mic must not start a turn."""
        ...

    def take_commands(self) -> list[ChatCommand]:
        """Return the changes to the chat asked for since the last call, and forget them.

        Returns
        -------
        list of ChatCommand
            Oldest first. Empty when there are none, as from a source with no display.
        """
        ...

    async def next_turn(self, turn: TurnInput, hear: Hear) -> HeardLine:
        """Wait for the next turn.

        Parameters
        ----------
        turn : TurnInput
            The session's quit flag and reply handles, its mic, what the last barge-in
            carried over, and the mute switch.
        hear : Hear
            Listens with the mic, as the loop would without a source.

        Returns
        -------
        HeardLine
            What the loop should do next.
        """
        ...


class LiveInput:
    """The mic, plus typed lines, a mute switch and edits to the chat, for a display to drive.

    Notes
    -----
    ``submit``, ``send``, ``mute``, ``unmute`` and ``toggle_mute`` are safe to call from any
    thread. A typed line stops the mic at once and is answered like a spoken one.
    Muting closes the mic device at once, and the session then waits for a typed
    line, ``unmute`` or quit. There is no barge-in watch while muted. A reply that
    starts muted is not watched, and muting during a reply ends the watch without
    interrupting the reply. Unmuting does not restart a watch that ended, so it
    applies from the next reply. Typing a line or pressing Escape still
    interrupts. A line typed while a reply is playing stops that reply, like
    speaking over it, unless ``submit`` is told not to.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._typed: deque[str] = deque()
        self._commands: deque[ChatCommand] = deque()
        self._muted = False
        self._last_key: float | None = None
        # Set to stop a recording in progress: a typed line, or a change of mute.
        self._interrupt = threading.Event()
        # Set by a mute mid-listen: the turn ends there, and words already heard are kept.
        self._wrap_up = threading.Event()
        # Seen on the first turn, so a typed line can stop the reply in flight and
        # muting can close the device at once.
        self._session: DuplexSession | None = None
        self._mic_release: Callable[[], None] | None = None
        # Set on the session's loop whenever anything changes, quit included, so a muted
        # wait notices at once.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._changed: asyncio.Event | None = None

    @property
    def muted(self) -> bool:
        """Whether the mic is muted, with its device closed."""
        return self._muted

    @property
    def typing(self) -> bool:
        """Whether a key was pressed in the last ``TYPING_HOLD_S`` seconds."""
        last = self._last_key
        return last is not None and time.monotonic() - last < TYPING_HOLD_S

    def note_typing(self) -> None:
        """Record a keystroke, so the mic starts no turn while the user types."""
        self._last_key = time.monotonic()

    def submit(self, text: str, *, interrupt: bool = True) -> None:
        """Queue a line as if the user had said it.

        Parameters
        ----------
        text : str
            The line. Blank text is ignored.
        interrupt : bool, optional
            Stop the voice of the reply that is playing, like a barge-in. False lets it finish and
            takes the line on the next turn.
        """
        text = text.strip()
        if not text:
            return
        with self._lock:
            self._typed.append(text)
        self._interrupt.set()
        self._note_change()
        if interrupt:
            self.stop_reply()

    def send(self, command: ChatCommand) -> None:
        """Ask the session to change the chat between turns.

        Parameters
        ----------
        command : ChatCommand
            The change.

        Notes
        -----
        A reply in flight is not stopped: the change waits until it is recorded. While the
        session is listening, the listen stops so the change is applied at once, and speech
        it had started to hear is dropped, as for a typed line.
        """
        with self._lock:
            self._commands.append(command)
        self._interrupt.set()
        self._note_change()

    def take_commands(self) -> list[ChatCommand]:
        """Return the changes asked for since the last call, and forget them.

        Returns
        -------
        list of ChatCommand
            Oldest first.
        """
        with self._lock:
            commands = list(self._commands)
            self._commands.clear()
        return commands

    def mute(self) -> None:
        """Close the mic device now, and stop a recording in progress."""
        self._set_muted(True)

    def unmute(self) -> None:
        """Let the mic open again on its next read."""
        self._set_muted(False)

    def toggle_mute(self) -> bool:
        """Flip the mute switch, for a single key binding.

        Returns
        -------
        bool
            True when the mic is now muted.
        """
        with self._lock:
            muted = self._muted = not self._muted
        self._after_mute(muted)
        return muted

    def _set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = muted
        self._after_mute(muted)

    def _after_mute(self, muted: bool) -> None:
        if muted:
            self._wrap_up.set()
            # The session's input stays open between readers, so muting closes it
            # here rather than waiting for the reply in flight to end.
            release = self._mic_release
            if release is not None:
                release()
        self._note_change()

    def stop_reply(self) -> None:
        """Stop the reply's voice, like speaking over it. The model still writes it in full.

        Notes
        -----
        Does nothing before the first turn or between turns.
        """
        session = self._session
        if session is not None:
            session.turn.stop_speech()

    def _note_change(self) -> None:
        # Any thread: the wait is woken on the session's own loop.
        loop, changed = self._loop, self._changed
        if loop is not None and changed is not None:
            with contextlib.suppress(RuntimeError):  # the session's loop has closed
                loop.call_soon_threadsafe(changed.set)

    def _take_typed(self) -> str | None:
        with self._lock:
            return self._typed.popleft() if self._typed else None

    def _has_typed(self) -> bool:
        with self._lock:
            return bool(self._typed)

    def _has_commands(self) -> bool:
        with self._lock:
            return bool(self._commands)

    def _join(self, turn: TurnInput) -> asyncio.Event:
        """Meet the session on its first turn: its loop, its mic and its quit."""
        loop = asyncio.get_running_loop()
        if self._changed is None or self._loop is not loop:
            self._loop = loop
            self._changed = asyncio.Event()
        if self._session is not turn.session:
            turn.session.on_quit(self._note_change)
        self._session = turn.session
        self._mic_release = turn.mic.release
        return self._changed

    async def next_turn(self, turn: TurnInput, hear: Hear) -> HeardLine:
        """Wait for a typed line or an utterance, whichever comes first.

        Parameters
        ----------
        turn : TurnInput
            The session's mic side.
        hear : Hear
            Listens with the mic.

        Returns
        -------
        HeardLine
            The typed line or the heard one, ``bye`` on quit, ``again`` when a change to
            the chat is waiting, so the loop applies it.
        """
        changed = self._join(turn)
        quit_requested = turn.session.quit_requested
        while True:
            if self._has_commands():
                return HeardLine("again")
            typed = self._take_typed()
            if typed is not None:
                return self._typed_line(turn, typed)
            if quit_requested.is_set():
                return HeardLine("bye")
            if self._muted:
                turn.mic.release()  # muted before the first turn: nothing had it yet
                changed.clear()
                if (
                    not self._muted
                    or self._has_typed()
                    or self._has_commands()
                    or quit_requested.is_set()
                ):
                    continue
                await changed.wait()
                continue
            self._interrupt.clear()
            self._wrap_up.clear()
            if self._has_typed() or self._has_commands() or self._muted:
                continue
            heard = await hear(self._interrupt, self._wrap_up)
            if self._interrupt.is_set() and not quit_requested.is_set():
                # A typed line or a change to the chat cut the recording short, so what
                # the mic caught is dropped.
                continue
            if self._wrap_up.is_set() and heard.kind != "line" and not quit_requested.is_set():
                continue  # muted before any words came through: wait out the mute
            return heard

    def _typed_line(self, turn: TurnInput, text: str) -> HeardLine:
        turn.carry.take_clip()  # the typed line replaces what the mic caught
        mark_turn()
        EVENTS.emit(Heard(text, 0.0))
        return HeardLine("line", text=text, started=time.perf_counter())
