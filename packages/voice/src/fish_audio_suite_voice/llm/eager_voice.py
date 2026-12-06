"""Speak the reply written early, holding its audio until the turn is confirmed.

With ``FISH_VOICE_EAGER_TTS`` the reply that starts being written at Fish's early end of turn
is also sent to Fish TTS at once, into a ``HeldSink``. When the turn is confirmed with the
same words, the reply takes this voice: the audio already made plays the moment it does,
instead of Fish starting to speak only then. When the user carried on, or the confirmed
words differ, the voice is cut and its audio thrown away.

With ``FISH_VOICE_EAGER_PLAY`` as well, an experiment, the voice is not held: it plays at
once on a sink of its own, and is cut the same way.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

from fish_audio_suite_voice.llm.token_pipe import TokenPipe
from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.tts.duck import Duck
from fish_audio_suite_voice.tts.held_sink import HeldSink
from fish_audio_suite_voice.tts.playback import PlaybackSink
from fish_audio_suite_voice.tts.reply_mark import ReplyMark
from fish_audio_suite_voice.tts.speaker import FishSpeaker
from fish_audio_suite_voice.tts.websocket import TtsResult

__all__ = [
    "EagerVoice",
    "PlayNow",
]

# Fish confirms a turn about half a second after its early end of turn. A voice nobody
# takes or drops in this long is dropped, so a turn that never arrives does not hold the
# TTS loop.
_HOLD_S: Final = 3.0
# How long a dropped voice is given to end before the reply's own voice starts.
_SETTLE_S: Final = 3.0


@dataclass(frozen=True, slots=True)
class PlayNow:
    """How an early voice plays at once instead of being held (``FISH_VOICE_EAGER_PLAY``).

    Attributes
    ----------
    sink : Callable
        Builds the sink it plays on, given the voice's stop flag, ``mark`` and ``duck``.
    mark : ReplyMark
        What the sink marks as it plays. The confirmed reply's barge-in watch reads it.
    duck : Duck or None
        The gain the sink applies, which the reply's barge-in lowers while Fish judges.
    """

    sink: Callable[[threading.Event, ReplyMark, Duck | None], PlaybackSink]
    mark: ReplyMark = field(default_factory=ReplyMark)
    duck: Duck | None = None


class EagerVoice:
    """A reply spoken early into a held sink, for the confirmed turn to take or to drop.

    Parameters
    ----------
    tts : FishSpeaker
        Speaks it.
    shape : PlaybackSink
        A sink like the one the reply will play on, never started.
    pipe : TokenPipe
        The early reply's tokens, closed when it ends.
    play : PlayNow or None, optional
        Play the voice at once instead of holding it.

    Attributes
    ----------
    play : PlayNow or None
        How it plays at once, or None while it is held.
    played : PlaybackSink or None
        The sink it plays on at once. The confirmed reply plays on it too.
    first_audio_at : float or None
        When the voice started playing, by ``time.perf_counter``.
    """

    def __init__(
        self,
        tts: FishSpeaker,
        shape: PlaybackSink,
        pipe: TokenPipe,
        *,
        play: PlayNow | None = None,
    ) -> None:
        self._tts = tts
        self._cancel = threading.Event()
        self._sink = HeldSink(shape, wait_s=_HOLD_S)
        self._taken = False
        # The reply's first-audio callback runs exactly once, whichever of the audio
        # starting and the reply taking the voice comes second: they race across threads.
        self._lock = threading.Lock()
        self._then: Callable[[], None] | None = None
        self._told = False
        self.play = play
        self.played: PlaybackSink | None = None
        self.first_audio_at: float | None = None
        if play is not None:
            self.played = play.sink(self._cancel, play.mark, play.duck)
            self._sink.release(self.played, self._started)
        self.task: asyncio.Task[TtsResult] = asyncio.create_task(
            asyncio.to_thread(
                tts.speak_stream,
                pipe,
                self._sink,
                cancel=self._cancel,
                on_first_audio=self._sink.first_audio,
            )
        )
        debug(
            "tts.eager start, playing now"
            if play is not None
            else "tts.eager start, held until the turn is confirmed"
        )

    @property
    def playing(self) -> bool:
        """Whether the voice plays at once instead of being held."""
        return self.play is not None

    def _started(self) -> None:
        with self._lock:
            self.first_audio_at = time.perf_counter()
            then = self._then if not self._told else None
            self._told = then is not None
        debug(
            "tts.eager audio started {} the turn was confirmed",
            "after" if self._taken else "before",
        )
        if then is not None:
            then()

    def drop(self) -> None:
        """Cut the voice and throw its audio away, unless the reply has taken it."""
        if self._taken or (self._sink.decided and not self.playing):
            return
        self._cancel.set()
        self._sink.drop()
        # Cutting a Fish turn closes its socket. Open the next one now, or the next reply
        # waits for it.
        self.task.add_done_callback(lambda _task: self._tts.warm())
        debug("tts.eager dropped")

    def take(
        self,
        sink: PlaybackSink,
        cancel: threading.Event,
        on_first_audio: Callable[[], None] | None,
    ) -> asyncio.Task[TtsResult]:
        """Play the voice on the reply's sink, from what it has made so far.

        Parameters
        ----------
        sink : PlaybackSink
            The reply's sink, not started yet. For a voice that plays at once, ``played``.
        cancel : threading.Event
            The reply's stop flag. Setting it cuts this voice, as it would the reply's own.
        on_first_audio : Callable or None
            The reply's first-audio callback, called when the voice starts playing.

        Returns
        -------
        asyncio.Task
            The TTS turn, which ends once the voice has played.
        """
        self._taken = True
        threading.Thread(
            target=_forward, args=(cancel, self._cancel), name="eager-tts-cancel", daemon=True
        ).start()
        if self.playing:
            # Already playing on ``played``, which the reply passed as ``sink``.
            with self._lock:
                self._then = on_first_audio
                tell = self.first_audio_at is not None and not self._told
                self._told = self._told or (tell and on_first_audio is not None)
            if tell and on_first_audio is not None:
                on_first_audio()
            if self.first_audio_at is None:
                debug("tts.eager taken, its audio has not started yet")
            else:
                debug(
                    "tts.eager taken, its audio had been playing for {:.0f}ms",
                    (time.perf_counter() - self.first_audio_at) * 1000,
                )
            return self.task
        self._sink.release(sink, on_first_audio)
        debug("tts.eager taken, playing what Fish has already spoken")
        return self.task

    async def settle(self) -> None:
        """Wait, briefly, for a dropped voice's TTS turn to end."""
        with contextlib.suppress(Exception):
            await asyncio.wait_for(asyncio.shield(self.task), _SETTLE_S)


def _forward(source: threading.Event, target: threading.Event) -> None:
    source.wait()
    target.set()
