"""One speaker output for the whole session, with room tone under every reply and every pause.

Without room tone each reply opens its own output and closes it at the end, so the speaker
plays true silence before, between and after replies. With room tone the session opens one
output and keeps it. PortAudio asks for each block of audio through a callback, which mixes
the room tone with whatever reply audio is waiting in a small queue. A reply only hands its
slices to the queue, so nothing on a Python thread has to keep the speaker fed in time.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Final

from fish_audio_suite_voice.capture.aec import EchoCanceller
from fish_audio_suite_voice.capture.pcm import SAMPLE_BYTES
from fish_audio_suite_voice.tts.reply_mark import ReplyMark
from fish_audio_suite_voice.tts.room_tone import RoomTone, mix

__all__ = [
    "SpeakerLine",
]

# How much reply audio the queue holds before a reply's write waits: enough that a late
# thread never starves the callback, little enough that a cut drops almost nothing heard.
_QUEUE_S: Final = 0.12
# How long closing waits for the bed to fade out.
_FADE_WAIT_S: Final = 0.6
# Beyond the queued audio itself, how long a finished reply waits for the queue to drain.
_DRAIN_GRACE_S: Final = 1.0


def _no_latency(_stream: Any) -> float:
    return 0.0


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
        size = frames * SAMPLE_BYTES
        with self._room:
            reply = self._take(size)
            playing = self._reply_on
            mark = self._mark
            self._room.notify_all()
        if getattr(status, "output_underflow", False):
            self._underflowed = True
        if reply and mark is not None:
            # These samples are heard once the device's own buffer has played out.
            mark.note(len(reply) / SAMPLE_BYTES / self.sample_rate + self.output_latency_s)
        padded = reply + bytes(size - len(reply))
        block = mix(padded, self.tone.next(frames, reply_playing=playing))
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

    def write_reply(self, pcm: bytes) -> bool:
        """Queue one slice of reply PCM, waiting while the queue is full.

        Parameters
        ----------
        pcm : bytes
            Mono 16-bit PCM at the line's rate.

        Returns
        -------
        bool
            True when the device ran dry since the last write, as PortAudio reports.
        """
        limit = round(self.sample_rate * _QUEUE_S) * SAMPLE_BYTES
        with self._room:
            cut = self._cut
            while self._queued >= limit and self._cut == cut and self._stream is not None:
                self._room.wait(timeout=_QUEUE_S)
            if self._cut != cut or self._stream is None:
                return False
            self._queue.append(pcm)
            self._queued += len(pcm)
        underflowed, self._underflowed = self._underflowed, False
        return underflowed

    def end_reply(self, *, kill: bool = False) -> None:
        """End a reply once it is heard or, with ``kill``, at once, dropping what is queued.

        Parameters
        ----------
        kill : bool, optional
            Empty the queue now, as a barge-in does, instead of waiting for it to play.
        """
        with self._room:
            if kill:
                self._queue.clear()
                self._queued = 0
                self._head = 0
                self._cut += 1
                self._room.notify_all()
            else:
                left_s = self._queued / SAMPLE_BYTES / self.sample_rate
                deadline = time.monotonic() + left_s + _DRAIN_GRACE_S
                while self._queued and self._stream is not None and time.monotonic() < deadline:
                    self._room.wait(timeout=_QUEUE_S)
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
