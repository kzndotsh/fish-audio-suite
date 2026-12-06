"""One speaker output for the whole session, with room tone under every reply and every pause.

Without room tone each reply opens its own output and closes it at the end, so the speaker
plays true silence before, between and after replies. With room tone the session opens one
output and keeps it. PortAudio asks for each block of audio through a callback, which mixes
the room tone with whatever reply audio is waiting in a small queue. A reply only hands its
slices to the queue, so nothing on a Python thread has to keep the speaker fed in time.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Final

import numpy as np

from fish_audio_suite_voice.capture.aec import EchoCanceller
from fish_audio_suite_voice.capture.pcm import SAMPLE_BYTES, SAMPLE_DTYPE
from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.tts.reply_mark import ReplyMark
from fish_audio_suite_voice.tts.room_tone import RoomTone, mix

__all__ = [
    "CallbackTiming",
    "SpeakerLine",
]

# How much reply audio the queue holds before a reply's write waits: enough that a late
# thread never starves the callback, little enough that a cut drops almost nothing heard.
_QUEUE_S: Final = 0.12
# How long closing waits for the bed to fade out.
_FADE_WAIT_S: Final = 0.6
# How long a cut reply takes to fade to silence: short enough to stop at once, long enough
# that the voice does not stop mid-waveform.
_CUT_FADE_S: Final = 0.02
# Beyond the queued audio itself, how long a finished reply waits for the queue to drain.
_DRAIN_GRACE_S: Final = 1.0


class CallbackTiming:
    """When PortAudio's callback ran: kept on its thread with plain arithmetic, read later.

    Nothing here logs or allocates in the callback, which must return in time. A reader
    on another thread takes the figures with ``take`` and logs them.
    """

    def __init__(self) -> None:
        self.last: float = 0.0  # time.perf_counter of the last callback
        self.period_ms: float = 0.0
        self.max_gap_ms: float = 0.0
        self.min_headroom_ms: float = math.inf
        self.idle_underflows: int = 0

    def note(self, frames: int, sample_rate: int, when: Any) -> None:
        """Record one callback: its gap from the last one and the device's headroom."""
        now = time.perf_counter()
        if self.last:
            self.max_gap_ms = max(self.max_gap_ms, (now - self.last) * 1000)
        self.last = now
        if sample_rate:
            self.period_ms = frames / sample_rate * 1000
        dac = getattr(when, "outputBufferDacTime", None)
        current = getattr(when, "currentTime", None)
        if isinstance(dac, float) and isinstance(current, float) and dac > 0:
            self.min_headroom_ms = min(self.min_headroom_ms, (dac - current) * 1000)

    def take(self) -> str:
        """Return the figures since the last ``take`` and start again."""
        headroom = "-" if math.isinf(self.min_headroom_ms) else f"{self.min_headroom_ms:.0f}ms"
        text = (
            f"period={self.period_ms:.1f}ms max_gap={self.max_gap_ms:.0f}ms min_headroom={headroom}"
        )
        self.max_gap_ms, self.min_headroom_ms = 0.0, math.inf
        return text


def _no_latency(_stream: Any) -> float:
    return 0.0


def _fade_out(pcm: bytes) -> bytes:
    """Fade 16-bit PCM from full to silence along an equal-power curve."""
    samples = np.frombuffer(pcm, dtype=SAMPLE_DTYPE).astype(np.float64)
    ramp = np.cos(np.pi / 2 * np.arange(samples.size) / samples.size)
    return np.rint(samples * ramp).astype(SAMPLE_DTYPE).tobytes()


class SpeakerLine:
    """A speaker output open for the session, with room tone mixed under replies and pauses.

    Parameters
    ----------
    open_stream : Callable
        Opens and starts a PortAudio output stream (``RawOutputStream``) that calls the
        given callback for each block, as ``callback(outdata, frames, time, status)``.
    tone : RoomTone
        The bed. Its sample rate is the line's.
    aec : EchoCanceller or None, optional
        Told everything the speaker plays, the bed included, so the bed is cancelled too.
    latency_of : Callable or None, optional
        Reads the stream's output latency in seconds. Zero when omitted.

    Notes
    -----
    The callback runs on PortAudio's thread. It takes what reply audio is queued, pads the
    rest of the block with silence, mixes the bed under it, and marks the reply's
    ``ReplyMark`` for the reply samples it played, so barge-in sees the reply as it is
    heard. A reply's ``write_reply`` waits while the queue is full, as a blocking write
    would. ``end_reply`` waits for the queue to play out or, for a cut, empties it at once.
    """

    def __init__(
        self,
        open_stream: Callable[[Callable[..., None]], Any],
        tone: RoomTone,
        *,
        aec: EchoCanceller | None = None,
        latency_of: Callable[[Any], float] | None = None,
    ) -> None:
        self._open_stream = open_stream
        self.tone = tone
        self.sample_rate: int = tone.sample_rate
        self._aec = aec
        self._latency_of: Callable[[Any], float] = latency_of or _no_latency
        self._room = threading.Condition()
        self._queue: deque[bytes] = deque()
        self._queued = 0  # bytes in the queue
        self._head = 0  # bytes of the first queued chunk already played
        self._cut = 0  # bumped by each cut, so a write waiting through one gives up
        self._reply_on = False
        self._mark: ReplyMark | None = None
        self._underflowed = False
        self._timing = CallbackTiming()
        self._played = 0  # bytes of the current reply the callback has played
        self._stream: Any = None
        self.output_latency_s: float = 0.0

    def __enter__(self) -> SpeakerLine:
        """Open the line.

        Returns
        -------
        SpeakerLine
            This line, open.
        """
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Fade the bed out and close the line."""
        self.close()

    def open(self) -> None:
        """Clear the echo canceller, start the bed fading in and open the stream."""
        if self._aec is not None:
            self._aec.clear()
        self.tone.fade_in()
        self._stream = self._open_stream(self.callback)
        self.output_latency_s = self._latency_of(self._stream)
        if self._aec is not None:
            self._aec.output_latency_s = self.output_latency_s

    def _take(self, size: int) -> bytes:
        """Take up to ``size`` bytes of queued reply audio. The caller holds ``_room``."""
        parts: list[bytes] = []
        while size > 0 and self._queue:
            chunk = self._queue[0]
            piece = chunk[self._head : self._head + size]
            parts.append(piece)
            size -= len(piece)
            self._head += len(piece)
            if self._head >= len(chunk):
                self._queue.popleft()
                self._head = 0
        taken = b"".join(parts)
        self._queued -= len(taken)
        return taken

    def callback(self, outdata: Any, frames: int, _time: Any, status: Any) -> None:
        """Fill one block: queued reply audio, padded with silence, over the bed.

        Parameters
        ----------
        outdata : buffer
            Where PortAudio wants ``frames`` mono 16-bit samples.
        frames : int
            Samples asked for.
        _time : object
            PortAudio's timing information. Unused.
        status : object
            PortAudio's flags. An output underflow is remembered for the next write.
        """
        self._timing.note(frames, self.sample_rate, _time)
        size = frames * SAMPLE_BYTES
        with self._room:
            reply = self._take(size)
            self._played += len(reply)
            mark = self._mark
            if getattr(status, "output_underflow", False):
                if self._reply_on:
                    self._underflowed = True
                else:  # only the bed was playing: no reply heard it
                    self._timing.idle_underflows += 1
            self._room.notify_all()
        if reply and mark is not None:
            # These samples are heard once the device's own buffer has played out.
            mark.note(len(reply) / SAMPLE_BYTES / self.sample_rate + self.output_latency_s)
        padded = reply + bytes(size - len(reply))
        # Lift the bed only under reply audio this block actually plays: a reply that stalls
        # neither lifts the bed nor holds off the long-gap dip, and a cut's faded tail keeps
        # the lift until it has played.
        block = mix(padded, self.tone.next(frames, reply_playing=bool(reply)))
        outdata[:] = block
        if self._aec is not None:
            self._aec.tap_playback(block, self.sample_rate)

    def begin_reply(self, mark: ReplyMark | None = None) -> None:
        """Start a reply: the speaking lift, and ``mark`` marked as its samples play.

        Parameters
        ----------
        mark : ReplyMark or None, optional
            Marked by the callback for each reply sample it plays.
        """
        with self._room:
            self._reply_on = True
            self._mark = mark
            self._played = 0
            idle, self._timing.idle_underflows = self._timing.idle_underflows, 0
        if idle:
            debug("tts.line {} underflow(s) while only room tone played", idle)

    def take_timing(self) -> str:
        """Return how the callback has kept time since the last call, and start again.

        Returns
        -------
        str
            ``period``, the time each block lasts, ``max_gap``, the longest time between two
            callbacks, and ``min_headroom``, the least audio the device still had queued
            when a callback ran. A gap well over the period means the callback ran late.
        """
        return self._timing.take()

    def write_reply(self, pcm: bytes) -> tuple[bool, bool]:
        """Queue one slice of reply PCM, waiting while the queue is full.

        Parameters
        ----------
        pcm : bytes
            Mono 16-bit PCM at the line's rate.

        Returns
        -------
        tuple[bool, bool]
            Whether the slice was queued (False when a cut or a close came first), and
            whether the device ran dry since the last write, as PortAudio reports.
        """
        limit = round(self.sample_rate * _QUEUE_S) * SAMPLE_BYTES
        with self._room:
            cut = self._cut

            def full() -> bool:
                # A slice never pushes the queue past its limit, but one is always let in.
                return self._queued > 0 and self._queued + len(pcm) > limit

            while full() and self._cut == cut and self._stream is not None:
                self._room.wait(timeout=_QUEUE_S)
            # A write that lost a race with a cut, or came after the reply ended, is dropped.
            if self._cut != cut or self._stream is None or not self._reply_on:
                return False, False
            self._queue.append(pcm)
            self._queued += len(pcm)
            underflowed, self._underflowed = self._underflowed, False
        return True, underflowed

    @property
    def played_bytes(self) -> int:
        """Bytes of the current reply the callback has handed to the device."""
        with self._room:
            return self._played

    @property
    def queue_s(self) -> float:
        """Seconds of reply audio the queue holds ahead of the device when it is full."""
        return _QUEUE_S

    def end_reply(self, *, kill: bool = False) -> None:
        """End a reply once it is heard or, with ``kill``, at once, fading out what is queued.

        Parameters
        ----------
        kill : bool, optional
            Cut the reply now, as a barge-in does, instead of waiting for it to play. The
            next 20 ms of it fade to silence and the rest is dropped, so the voice tails off
            instead of stopping mid-waveform, which is heard as a click.
        """
        with self._room:
            if kill:
                tail = self._take(round(self.sample_rate * _CUT_FADE_S) * SAMPLE_BYTES)
                self._queue.clear()
                self._queued = 0
                self._head = 0
                if tail:
                    faded = _fade_out(tail)
                    self._queue.append(faded)
                    self._queued = len(faded)
                self._cut += 1
                self._room.notify_all()
            else:
                left_s = self._queued / SAMPLE_BYTES / self.sample_rate
                deadline = time.monotonic() + left_s + _DRAIN_GRACE_S
                while self._queued and self._stream is not None and time.monotonic() < deadline:
                    self._room.wait(timeout=_QUEUE_S)
                # What could not play in time must not leak into the next reply.
                self._queue.clear()
                self._queued = 0
                self._head = 0
            self._reply_on = False
            self._mark = None
        if not kill:
            # What left the queue is still in the device's own buffer.
            time.sleep(self.output_latency_s)

    def close(self) -> None:
        """Fade the bed out, then stop and close the stream."""
        self.tone.fade_out()
        deadline = time.monotonic() + _FADE_WAIT_S + self.output_latency_s
        while not self.tone.silent and time.monotonic() < deadline:
            time.sleep(0.02)
        with self._room:
            stream = self._stream
            self._stream = None
            self._room.notify_all()
        if stream is None:
            return
        with contextlib.suppress(Exception):
            stream.stop()
        with contextlib.suppress(Exception):
            stream.close()
