"""The microphone: one input per session, read as 30 ms frames at 16 kHz.

A reader thread runs every frame through the session's ``EchoCanceller`` (gain,
noise suppression, and echo cancellation while the speaker plays) and keeps
``KEPT_S`` seconds, so readers that take turns miss nothing.

A stream that stops delivering audio is shut, not left open: PortAudio's ALSA backend
retries a broken capture device forever, with two lines on stderr per attempt, and a
long-lived daemon once filled its log with gigabytes of them. The next read reopens the
device after a growing pause, and gives up with an ``AudioDeviceError`` after a few tries.
"""

from __future__ import annotations

import contextlib
import itertools
import queue
import threading
import time
from collections import deque
from collections.abc import Iterator
from typing import Any, Final, Protocol, Self

from fish_audio_suite_kit import MS_PER_S
from fish_audio_suite_voice.capture.aec import EchoCanceller
from fish_audio_suite_voice.capture.pcm import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, take_frames
from fish_audio_suite_voice.capture.portaudio import (
    AudioDeviceError,
    describe_stream,
    load_sounddevice,
    open_audio,
    pcm_stream_kwargs,
)
from fish_audio_suite_voice.config.tune import AecTune
from fish_audio_suite_voice.logutil.debug import debug, warn
from fish_audio_suite_voice.session.cancel import StopFlag

__all__ = [
    "KEPT_S",
    "MAX_STALLS",
    "REOPEN_PAUSE_S",
    "STALL_S",
    "Mic",
    "SessionMic",
]

# How long a read waits for audio before it checks the stop flag again.
_POLL_S: Final = 0.2
# About two seconds of PortAudio blocks queued for the reader thread. Anything
# older is the past, so the oldest makes room for the newest.
_MAX_BACKLOG: Final = 2 * MS_PER_S // FRAME_MS
#: Seconds of cleaned frames kept for readers. A barge-in lets the model finish
#: its reply before the next listen reads on, so this covers that wait (about 1 MB).
KEPT_S: Final = 30
_KEPT_FRAMES: Final = KEPT_S * MS_PER_S // FRAME_MS
#: Seconds without a single block from an open input before it counts as stalled. A working
#: input delivers a block every 30 ms whether or not anyone reads it, so this only trips on a
#: device that broke (an xrun ALSA cannot recover from, a sleep and wake, an unplugged mic).
STALL_S: Final = 5.0
#: Stalls in a row a read sits through, reopening the device after each, before it gives up.
MAX_STALLS: Final = 4
#: The pause before reopening after the second stall in a row. It doubles with each one after;
#: the first reopen does not wait.
REOPEN_PAUSE_S: Final = 0.5
#: Blocks a reopened input must deliver (about ten seconds) before its stalls stop counting.
_HEALTHY_BLOCKS: Final = 10 * MS_PER_S // FRAME_MS


class Mic(Protocol):
    """Where the listen, streaming and barge-in readers get their audio.

    Notes
    -----
    ``aec`` is the session's echo canceller. ``frames`` yields frames it has
    already cleaned, and barge-in reads it to know whether the speaker is playing.
    """

    @property
    def aec(self) -> EchoCanceller:
        """The echo canceller that cleans these frames."""
        ...

    @property
    def position(self) -> int:
        """The number of the next frame to arrive."""
        ...

    def frames(self, stop: StopFlag | None, since: int | None = None) -> Iterator[bytes]:
        """Yield 30 ms int16 frames until ``stop`` is set.

        Parameters
        ----------
        stop : StopFlag or None
            Ends the stream when set. None reads until the caller stops iterating.
        since : int or None, optional
            The ``position`` to read from, so a reader can pick up where another
            stopped. None reads from now.

        Returns
        -------
        Iterator
            One frame of ``capture.pcm.FRAME_BYTES`` bytes at a time.
        """
        ...

    def release(self) -> None:
        """Close the device and forget what it heard, as mute does. A later read reopens it."""
        ...

    def recent(self, since: int) -> list[bytes]:
        """Return the frames kept from position ``since`` up to now, without waiting."""
        ...


def _no_aec() -> EchoCanceller:
    return EchoCanceller(AecTune.off())


def _shut(stream: Any) -> None:
    with contextlib.suppress(Exception):
        stream.stop()
    with contextlib.suppress(Exception):
        stream.close()


class SessionMic:
    """One PortAudio input for a whole session, with every frame numbered.

    Parameters
    ----------
    device : str or int or None, optional
        PortAudio input. None uses the host default.
    aec : EchoCanceller or None, optional
        Cleans each frame as it arrives. None passes the mic through untouched.

    Notes
    -----
    The input opens on the first read and stays open until ``close``. One
    thread cleans every frame in order and keeps the last ``KEPT_S`` seconds, so a
    reader that starts late, or picks up where another stopped, misses
    nothing. Opening and closing it per read would lose the audio between
    readers, such as the start of the words that tripped a barge-in.
    """

    def __init__(self, device: str | int | None = None, aec: EchoCanceller | None = None) -> None:
        self.device = device
        self.aec: EchoCanceller = aec if aec is not None else _no_aec()
        self._ring: deque[bytes] = deque(maxlen=_KEPT_FRAMES)
        self._next = 0
        self._ready = threading.Condition()
        self._failure: Exception | None = None
        self._opening = threading.Lock()
        self._closed = threading.Event()
        self._stream: Any = None
        self._reader: threading.Thread | None = None
        # Counted on PortAudio's thread, logged and reset when the device closes: blocks PortAudio
        # lost before we got them, and blocks we threw away because nothing read them.
        self.overflows: int = 0
        self.dropped: int = 0
        self._running = threading.Event()
        # The stream the reader thread found stalled and aborted, until a read reopens it.
        self._stalled: Any = None
        # Stalls in a row, reset once a stream delivers ``_HEALTHY_BLOCKS``.
        self.stalls: int = 0

    def __enter__(self) -> Self:
        """Return the mic. It opens on the first read."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the input."""
        self.close()

    @property
    def position(self) -> int:
        """The number of the next frame to arrive. ``frames(since=...)`` reads from one."""
        with self._ready:
            return self._next

    def frames(self, stop: StopFlag | None, since: int | None = None) -> Iterator[bytes]:
        """Yield cleaned frames until ``stop`` is set.

        Parameters
        ----------
        stop : StopFlag or None
            Ends the stream when set.
        since : int or None, optional
            The ``position`` to read from. None reads from now. A frame older than
            the ``KEPT_S`` seconds kept is skipped.

        Yields
        ------
        bytes
            One 30 ms int16 frame.

        Raises
        ------
        AudioDeviceError
            When the device cannot open, or stalled ``MAX_STALLS`` times in a row.
        Exception
            Whatever else stopped the input.
        """
        with self._ready:
            index = self._next if since is None else since
        # Mute sets the stop flag before it releases the device, so a reader that
        # is already stopped must not open it again.
        if stop is not None and stop.is_set():
            return
        # Opened after the start is fixed, so a first read misses nothing the
        # device delivers while it opens.
        self._open()
        while stop is None or not stop.is_set():
            with self._ready:
                if self._failure is not None:
                    raise self._failure
                stalled = self._stalled is not None
            if stalled:
                if not self._revive(stop):
                    return
                continue
            with self._ready:
                if index >= self._next:
                    self._ready.wait(_POLL_S)
                    continue
                oldest = self._next - len(self._ring)
                index = max(index, oldest)
                batch = list(itertools.islice(self._ring, index - oldest, None))
            for frame in batch:
                if stop is not None and stop.is_set():
                    return
                index += 1
                yield frame

    def recent(self, since: int) -> list[bytes]:
        """Return the frames kept from position ``since`` up to now, without waiting.

        Parameters
        ----------
        since : int
            A ``position``. Frames older than the ``KEPT_S`` seconds kept are left out.

        Returns
        -------
        list of bytes
            The frames, oldest first. Empty when none arrived since then.
        """
        with self._ready:
            oldest = self._next - len(self._ring)
            return list(itertools.islice(self._ring, max(0, since - oldest), None))

    def release(self) -> None:
        """Close the device and drop the audio kept, as mute does. A later read reopens it.

        Notes
        -----
        Positions keep counting across a release, so an old ``since`` is simply
        older than anything kept.
        """
        # Torn down under the lock, so a read cannot open a second stream on the
        # device before this one has stopped.
        with self._opening:
            self._running.clear()
            stream, self._stream = self._stream, None
            reader, self._reader = self._reader, None
            if stream is not None:
                _shut(stream)
                debug(
                    "listen.mic closed, {} PortAudio overflow(s), {} block(s) dropped unread",
                    self.overflows,
                    self.dropped,
                )
                self.overflows = self.dropped = 0  # each open reports its own
            if reader is not None:
                reader.join(timeout=_POLL_S * 5)
            with self._ready:
                self._ring.clear()
                self._failure = None
                self._stalled = None
            self.stalls = 0

    def close(self) -> None:
        """Release the device for good. Safe to call more than once."""
        self._closed.set()
        self.release()

    def _revive(self, stop: StopFlag | None) -> bool:
        """Shut the stalled stream and open the device again, after a pause.

        Returns
        -------
        bool
            False when ``stop`` was set during the pause, so nothing reopened.

        Raises
        ------
        AudioDeviceError
            After ``MAX_STALLS`` stalls in a row. The count starts again, so a later read
            tries the device afresh.
        """
        with self._opening:
            with self._ready:
                stalled, self._stalled = self._stalled, None
            if stalled is not None and stalled is self._stream:
                self._running.clear()
                reader, self._reader = self._reader, None
                self._stream = None
                _shut(stalled)
                debug(
                    "listen.mic closed stalled, {} PortAudio overflow(s), {} block(s) dropped unread",
                    self.overflows,
                    self.dropped,
                )
                self.overflows = self.dropped = 0  # each open reports its own
                if reader is not None:
                    reader.join(timeout=_POLL_S * 5)
            stalls = self.stalls
            if stalls >= MAX_STALLS:
                self.stalls = 0
                which = "the default device" if self.device is None else f"device {self.device!r}"
                raise AudioDeviceError(
                    f"the microphone ({which}) stopped delivering audio {stalls} times in a "
                    "row. Check that it is connected, or restart the audio server (PipeWire "
                    "or PulseAudio)."
                )
        # The first reopen is at once, so a listen after a sleep and wake does not wait.
        pause = 0.0 if stalls <= 1 else REOPEN_PAUSE_S * 2 ** (stalls - 2)
        debug("listen.mic stalled ({} in a row), reopening in {:.1f}s", stalls, pause)
        deadline = time.monotonic() + pause
        while (left := deadline - time.monotonic()) > 0:
            if stop is not None and stop.is_set():
                return False
            time.sleep(min(left, _POLL_S))
        if stop is not None and stop.is_set():
            return False
        self._open()
        return True

    def _stall(self, stream: Any, running: threading.Event) -> None:
        """Abort ``stream`` for the reader thread, which got nothing from it for ``STALL_S``.

        Notes
        -----
        Aborting stops PortAudio's own retry loop, the one that writes to stderr. The stream
        is closed by the next read, which reopens the device, or by ``release``. When
        ``release`` or a reopen holds the lock, it is shutting this stream already.
        """
        if not self._opening.acquire(blocking=False):
            return
        try:
            if self._stream is not stream or not running.is_set():
                return
            self.stalls += 1
            with contextlib.suppress(Exception):
                stream.abort()
            running.clear()
            warn(
                f"[mic] no audio from the microphone for {STALL_S:.0f}s; closed it "
                f"({self.stalls} in a row). The next listen reopens it."
            )
            with self._ready:
                self._stalled = stream
                self._ready.notify_all()
        finally:
            self._opening.release()

    def _open(self) -> None:
        with self._opening:
            if self._stream is not None or self._closed.is_set():
                return
            sd = load_sounddevice()
            blocks: queue.Queue[bytes] = queue.Queue(maxsize=_MAX_BACKLOG)

            def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
                del frames, time_info
                if getattr(status, "input_overflow", False):
                    self.overflows += 1
                # PortAudio's thread is the only writer, so after one block is taken
                # out there is room again.
                if blocks.full():
                    with contextlib.suppress(queue.Empty):
                        blocks.get_nowait()
                        self.dropped += 1
                blocks.put_nowait(bytes(indata))

            stream = open_audio(
                sd,
                lambda: sd.RawInputStream(
                    **pcm_stream_kwargs(SAMPLE_RATE, self.device),
                    blocksize=FRAME_SAMPLES,
                    callback=callback,
                ),
                self.device,
                "microphone",
            )
            running = threading.Event()
            running.set()
            reader = threading.Thread(
                target=self._read, args=(stream, blocks, running), name="mic", daemon=True
            )
            # Cleared before the reader starts, so a failure it hits at once is kept.
            with self._ready:
                self._failure = None
            try:
                open_audio(sd, stream.start, self.device, "microphone")
                describe_stream(sd, stream, "microphone")
                reader.start()
            except BaseException:
                running.clear()
                _shut(stream)
                raise
            self._running = running
            self._stream = stream
            self._reader = reader

    def _read(self, stream: Any, blocks: queue.Queue[bytes], running: threading.Event) -> None:
        pending = bytearray()
        last = time.monotonic()
        delivered = 0
        try:
            while running.is_set():
                try:
                    chunk = blocks.get(timeout=_POLL_S)
                except queue.Empty:
                    if time.monotonic() - last >= STALL_S:
                        self._stall(stream, running)
                    continue
                last = time.monotonic()
                delivered += 1
                if delivered == _HEALTHY_BLOCKS:
                    self.stalls = 0
                for frame in take_frames(pending, chunk):
                    # Cleaned as it arrives, so the echo canceller sees the mic and
                    # the speaker in step even while no one is reading.
                    clean = self.aec.clean(frame)
                    with self._ready:
                        # A release may have cleared the ring while this frame was
                        # being cleaned. It belongs to before the mute, so drop it.
                        if not running.is_set():
                            return
                        self._ring.append(clean)
                        self._next += 1
                        self._ready.notify_all()
        except Exception as exc:  # noqa: BLE001 - mic-thread boundary, handed to the readers
            with self._ready:
                self._failure = exc
                self._ready.notify_all()
