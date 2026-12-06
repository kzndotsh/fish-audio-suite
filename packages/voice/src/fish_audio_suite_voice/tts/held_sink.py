"""A sink that holds a reply's audio until it is told where to play it, or to drop it.

A reply spoken early, while the user may still be finishing, must not be heard until the
turn is confirmed. Fish speaks it into a ``HeldSink``, which keeps the audio. Once the turn
is confirmed, ``release`` hands it the reply's real sink: the held audio plays at once and
the rest goes straight through. When the user carried on, ``drop`` throws it all away.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from fish_audio_suite_kit import AudioFormat
from fish_audio_suite_voice.tts.playback import PlaybackSink, sink_format, sink_output_latency
from fish_audio_suite_voice.tts.turn import call_on_tts_loop

__all__ = [
    "HeldSink",
]


class HeldSink:
    """Keep a reply's audio until ``release`` names its sink, or ``drop`` ends it.

    Parameters
    ----------
    shape : PlaybackSink
        A sink of the kind the reply will play on, never started. Fish is asked for its
        format, and the call character is chosen for it, as for the real one.
    wait_s : float
        How long ``finish`` waits to be released or dropped before it drops the audio.

    Notes
    -----
    ``start``, ``write`` and ``finish`` are called on the TTS loop's thread, and so is the
    flush that ``release`` schedules there, so the held audio always plays before what
    follows it. ``finish`` waits for the decision, since a short reply can be spoken in
    full before the turn is confirmed: the TTS turn then ends only once it has played.
    """

    def __init__(self, shape: PlaybackSink, *, wait_s: float) -> None:
        self.stands_for: PlaybackSink = shape
        self.audio_format: AudioFormat = sink_format(shape)
        self._wait_s = wait_s
        self._held: list[bytes] = []
        self._real: PlaybackSink | None = None
        self._on_first_audio: Callable[[], None] | None = None
        self._audio_arrived = False
        self._flushed = False
        self._error: BaseException | None = None
        self._decided = threading.Event()

    @property
    def output_latency_s(self) -> float:
        """The real sink's device buffer once released, else nothing."""
        return sink_output_latency(self._real) if self._real is not None else 0.0

    def start(self) -> None:
        """Do nothing: the real sink is started when the audio is released."""

    def write(self, chunk: bytes) -> None:
        """Keep ``chunk``, or play it once the audio is released.

        Parameters
        ----------
        chunk : bytes
            Audio in ``audio_format``.

        Raises
        ------
        BaseException
            What the real sink raised while the held audio was flushed into it.
        """
        self._raise_flush_error()
        if self._flushed and self._real is not None:
            self._real.write(chunk)
        else:
            self._held.append(chunk)

    def first_audio(self) -> None:
        """Note Fish's first audio. The reply's own callback runs when it starts playing."""
        self._audio_arrived = True
        if self._flushed and self._on_first_audio is not None:
            self._on_first_audio()

    def release(self, real: PlaybackSink, on_first_audio: Callable[[], None] | None) -> None:
        """Play the held audio on ``real`` now, and send it everything that follows.

        Parameters
        ----------
        real : PlaybackSink
            The reply's sink, not started yet.
        on_first_audio : Callable or None
            The reply's own first-audio callback, called when its audio starts playing.
        """
        self._real = real
        self._on_first_audio = on_first_audio
        self._decided.set()
        call_on_tts_loop(self._flush)

    def drop(self) -> None:
        """Throw the held audio away. Nothing is played."""
        self._decided.set()

    @property
    def decided(self) -> bool:
        """Whether the audio was released or dropped."""
        return self._decided.is_set()

    def _flush(self) -> None:
        if self._real is None or self._flushed:
            return
        self._flushed = True
        try:
            self._real.start()
            held, self._held = self._held, []
            if self._audio_arrived and self._on_first_audio is not None:
                self._on_first_audio()
            for chunk in held:
                self._real.write(chunk)
        except Exception as exc:  # noqa: BLE001 - raised again inside the TTS turn
            self._error = exc

    def _raise_flush_error(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def finish(self, *, kill: bool = False) -> None:
        """Wait to be released or dropped, then play out or drop what is held.

        Parameters
        ----------
        kill : bool, optional
            True when the turn was cut. The real sink drops what it has not played.

        Raises
        ------
        BaseException
            What the real sink raised while the held audio was flushed into it.
        """
        self._decided.wait(self._wait_s)
        if self._real is None:
            self._held.clear()
            return
        self._flush()
        self._raise_flush_error()
        self._real.finish(kill=kill)

    def bytes_played(self) -> int:
        """Return what the real sink accepted, or 0 while the audio is held.

        Returns
        -------
        int
            Bytes accepted for playback.
        """
        return self._real.bytes_played() if self._flushed and self._real is not None else 0
