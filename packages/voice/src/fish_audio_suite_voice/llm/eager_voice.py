"""Speak the reply written early, holding its audio until the turn is confirmed.

With ``FISH_VOICE_EAGER_TTS`` the reply that starts being written at Fish's early end of turn
is also sent to Fish TTS at once, into a ``HeldSink``. When the turn is confirmed with the
same words, the reply takes this voice: the audio already made plays the moment it does,
instead of Fish starting to speak only then. When the user carried on, or the confirmed
words differ, the voice is cut and its audio thrown away.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable
from typing import Final

from fish_audio_suite_voice.llm.token_pipe import TokenPipe
from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.tts.held_sink import HeldSink
from fish_audio_suite_voice.tts.playback import PlaybackSink
from fish_audio_suite_voice.tts.speaker import FishSpeaker
from fish_audio_suite_voice.tts.websocket import TtsResult

__all__ = [
    "EagerVoice",
]

# Fish confirms a turn about half a second after its early end of turn. A voice nobody
# takes or drops in this long is dropped, so a turn that never arrives does not hold the
# TTS loop.
_HOLD_S: Final = 3.0
# How long a dropped voice is given to end before the reply's own voice starts.
_SETTLE_S: Final = 3.0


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
    """

    def __init__(self, tts: FishSpeaker, shape: PlaybackSink, pipe: TokenPipe) -> None:
        self._tts = tts
        self._cancel = threading.Event()
        self._sink = HeldSink(shape, wait_s=_HOLD_S)
        self._taken = False
        self.task: asyncio.Task[TtsResult] = asyncio.create_task(
            asyncio.to_thread(
                tts.speak_stream,
                pipe,
                self._sink,
                cancel=self._cancel,
                on_first_audio=self._sink.first_audio,
            )
        )
        debug("tts.eager start, held until the turn is confirmed")

    def drop(self) -> None:
        """Cut the voice and throw its audio away, unless the reply has taken it."""
        if self._taken or self._sink.decided:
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
            The reply's sink, not started yet.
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
