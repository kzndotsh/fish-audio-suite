"""Playback sinks for Fish audio: the sound card, a file, stdout, or mpv for mp3."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final, Protocol, get_args, runtime_checkable

from fish_audio_suite_kit import MS_PER_S, AudioFormat, SuiteDefaults
from fish_audio_suite_voice.capture.aec import EchoCanceller
from fish_audio_suite_voice.capture.pcm import (
    SAMPLE_BYTES,
    even_pcm,
    pcm_rms,
    wav_rate,
    write_mono_wav,
)
from fish_audio_suite_voice.capture.portaudio import (
    describe_stream,
    load_sounddevice,
    open_audio,
    pcm_stream_kwargs,
)
from fish_audio_suite_voice.config.playback_kind import PlaybackKind, parse_playback
from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.session.events import EVENTS, OutputLevel
from fish_audio_suite_voice.tts.duck import Duck
from fish_audio_suite_voice.tts.reply_mark import ReplyMark
from fish_audio_suite_voice.tts.room_tone import RoomTone
from fish_audio_suite_voice.tts.speaker_line import SpeakerLine
from fish_audio_suite_voice.tts.tune import RoomToneTune

__all__ = [
    "FileSink",
    "MpvSink",
    "PlaybackSink",
    "SounddeviceSink",
    "StdoutSink",
    "dac_slice_bytes",
    "duplex_playback_problem",
    "iter_pcm_slices",
    "make_sink",
    "open_speaker_line",
    "sink_format",
    "sink_output_latency",
]

_DEFAULT_RATE: Final = SuiteDefaults().sample_rate
_AUDIO_FORMATS: Final[tuple[AudioFormat, ...]] = get_args(AudioFormat)


@runtime_checkable
class PlaybackSink(Protocol):
    """Where one TTS turn writes audio.

    ``start`` opens the device or file. ``write`` accepts encoded or PCM
    chunks. ``finish`` closes them; ``kill=True`` means barge-in, so mpv
    should stop instead of playing out the buffer. ``bytes_played`` is what
    the sink accepted for playback, which ``spoken_so_far`` is cut to.

    A sink may also set ``audio_format`` (``"pcm"``, ``"wav"``, ``"mp3"`` or ``"opus"``)
    to say what it takes, and the speaker asks Fish for that format. A sink without it
    is sent 16-bit mono PCM, so a custom sink need not declare it. ``sink_format`` reads it.
    And it may set ``output_latency_s``, the seconds of audio it holds before they are
    heard, which the spoken-prefix estimate discounts; ``sink_output_latency`` reads it, and
    a sink without it counts as 0.
    """

    def start(self) -> None:
        """Open the sink. Called once per turn."""

    def write(self, chunk: bytes) -> None:
        """Append one audio chunk.

        Parameters
        ----------
        chunk : bytes
            PCM or encoded audio, depending on the sink.
        """

    def finish(self, *, kill: bool = False) -> None:
        """Close the sink.

        Parameters
        ----------
        kill : bool, optional
            True on barge-in or Ctrl+C. The sink should drop unplayed audio.
        """

    def bytes_played(self) -> int:
        """Return how many bytes were accepted for playback.

        Returns
        -------
        int
            Used to trim ``spoken_so_far`` when the turn was cancelled mid-word.
        """
        ...


OUTPUT_LEVEL_EVERY_S: Final = (
    0.09  # one level per this much audio: as often as the mic's, so a strip scrolls evenly
)


class _LevelTap:
    """Reports how loud the audio being played is, a few times a second.

    Parameters
    ----------
    sample_rate : int
        Samples per second of the mono int16 audio fed in.
    """

    def __init__(self, sample_rate: int) -> None:
        self._block = max(SAMPLE_BYTES, round(sample_rate * OUTPUT_LEVEL_EVERY_S) * SAMPLE_BYTES)
        self._pending = b""

    def feed(self, pcm: bytes) -> bool:
        """Add audio that is going to the speaker, and report each full block of it.

        Returns True when a block was reported.
        """
        self._pending += pcm
        reported = False
        while len(self._pending) >= self._block:
            block, self._pending = self._pending[: self._block], self._pending[self._block :]
            EVENTS.emit(OutputLevel(pcm_rms(block)))
            reported = True
        return reported

    def clear(self) -> None:
        """Forget a part-filled block, as at the start of a turn."""
        self._pending = b""


class _Played:
    # Every shipped sink but mpv plays or stores 16-bit mono PCM.
    audio_format: AudioFormat = "pcm"

    def __init__(self) -> None:
        self._played = 0
        self.output_latency_s: float = 0.0

    def _reset_played(self) -> None:
        self._played = 0

    def _count(self, chunk: bytes) -> None:
        self._played += len(chunk)

    def bytes_played(self) -> int:
        """Return bytes accepted by this sink since the last start."""
        return self._played


class FileSink(_Played):
    """Collect a turn and write it as WAV or raw PCM on finish."""

    def __init__(self, path: Path, *, sample_rate: int = _DEFAULT_RATE, wav: bool = True) -> None:
        super().__init__()
        self.path: Path = path
        self.sample_rate: int = wav_rate(sample_rate)
        self.wav: bool = wav
        self._buf = bytearray()

    def start(self) -> None:
        """Clear the buffer for a new turn."""
        self._buf.clear()
        self._reset_played()

    def write(self, chunk: bytes) -> None:
        """Append one encoded or PCM chunk. It is not played until finish."""
        if not chunk:
            return
        self._buf.extend(chunk)

    def finish(self, *, kill: bool = False) -> None:
        """Write the buffer unless it is empty or barge-in asked to drop it."""
        # An empty or cancelled turn must not replace the last file, and
        # history must not record audio the file never received.
        if kill or not self._buf:
            return
        # A trailing odd byte is half an int16 sample. The data chunk would
        # not match the block align, and a strict reader rejects the file.
        pcm = even_pcm(bytes(self._buf))
        if not pcm:
            return
        # Count only after the file is on disk, so a full disk that raises
        # does not leave history saying the user heard the reply.
        if self.wav:
            write_mono_wav(str(self.path), pcm, self.sample_rate)
        else:
            self.path.write_bytes(pcm)
        self._played = len(pcm)


class StdoutSink(_Played):
    """Write raw PCM chunks to stdout."""

    def __init__(self) -> None:
        super().__init__()
        self._odd = b""

    def start(self) -> None:
        """Reset the played-byte counter and any held half-sample."""
        self._reset_played()
        self._odd = b""

    def write(self, chunk: bytes) -> None:
        """Write aligned PCM, holding a trailing odd byte for the next chunk."""
        if not chunk:
            return
        # An odd chunk shifts every later int16 sample by one byte.
        data = self._odd + chunk
        self._odd = b""
        if len(data) % SAMPLE_BYTES:
            self._odd = data[-1:]
            data = data[:-1]
        if not data:
            return
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
        self._count(data)

    def finish(self, *, kill: bool = False) -> None:
        """Drop a held half-sample. It is not a complete int16."""
        del kill
        self._odd = b""


DAC_SLICE_MS: Final = 30
# A normal finish lets mpv play out what it holds, up to this long.
_MPV_WAIT_S: Final = 90
_MPV_KILL_S: Final = 2
# A small buffer keeps the first words quick.
_MPV_BUFFER_S: Final = 0.2
_MPV_POLL_S: Final = 0.05  # how often a draining mpv checks for a stop


def dac_slice_bytes(sample_rate: int) -> int:
    """Return an even int16 byte count for one DAC slice of ``DAC_SLICE_MS``."""
    return max(1, sample_rate * DAC_SLICE_MS // MS_PER_S) * SAMPLE_BYTES


def iter_pcm_slices(chunk: bytes, slice_bytes: int) -> Iterator[bytes]:
    """Yield even PCM pieces of ``slice_bytes``, or the whole chunk when that is 0."""
    if slice_bytes <= 0:
        if chunk:
            yield chunk
        return
    for i in range(0, len(chunk), slice_bytes):
        piece = even_pcm(chunk[i : i + slice_bytes])
        if piece:
            yield piece


class SounddeviceSink(_Played):
    """Play PCM through PortAudio in about 30 ms slices.

    Notes
    -----
    ``output_latency_s`` is the device buffer reported by PortAudio, so the
    spoken-prefix estimate can discount audio that has not been heard yet.
    The far-end tap used by AEC (``aec``) is filled before each blocking write,
    so the reference matches what is about to hit the speaker. The stream's
    output latency is recorded on it so the barge gate can align the reference.
    Without ``aec`` nothing is tapped. ``on_played``, when given, is called with the
    seconds of the turn the listener has heard (what was played, less the device buffer)
    each time a level is reported, so it costs the write loop one call per level. ``duck``,
    when given, sets the gain of each slice, before the far-end tap. ``reply_mark``, when
    given, is marked with each slice of the reply, so barge-in can tell whether the reply
    is playing from the reply alone, not from everything sent to the speaker. ``line``,
    when given, is the session's open speaker line: the sink then opens no stream of its
    own, writes its slices through the line, which mixes room tone under them, and ends
    the reply on it instead of closing it. Missing
    PortAudio raises ``PortAudioMissingError`` when the stream opens, not at import.
    """

    output_latency_s: float

    def __init__(
        self,
        *,
        sample_rate: int = _DEFAULT_RATE,
        device: str | int | None = None,
        cancel: threading.Event | None = None,
        aec: EchoCanceller | None = None,
        latency: str = "low",
        on_played: Callable[[float], None] | None = None,
        duck: Duck | None = None,
        reply_mark: ReplyMark | None = None,
        line: SpeakerLine | None = None,
    ) -> None:
        super().__init__()
        self._reply_mark = reply_mark
        self._line = line
        self.latency = latency
        self._duck = duck
        self._on_played = on_played
        self.sample_rate: int = wav_rate(sample_rate)
        self.device: str | int | None = device
        self._cancel = cancel
        self._aec = aec
        self._stream: Any = None
        self._odd = b""
        self._tap = _LevelTap(self.sample_rate)
        self._wrote_at = 0.0  # when the last slice went to the device
        self._chunk_idle_ms = 0.0
        # This reply's underruns by reason, logged when it ends.
        self._underruns: dict[str, int] = {}

    def start(self) -> None:
        """Open a PortAudio output stream and clear the far-end tap, or start on the line."""
        self._reset_played()
        self._odd = b""
        self._tap.clear()
        self._wrote_at = 0.0
        self._underruns = {}
        if self._line is not None:
            # The session's line is already open and the echo canceller already knows it.
            self._stream = self._line
            # Played bytes are counted as the line plays them, so only the device buffer
            # is still ahead of the listener.
            self.output_latency_s = self._line.output_latency_s
            # The line marks the reply as its samples reach the speaker.
            self._line.begin_reply(self._reply_mark)
            return
        sd = load_sounddevice()
        if self._aec is not None:
            self._aec.clear()
        stream = open_audio(
            sd,
            lambda: sd.RawOutputStream(
                **pcm_stream_kwargs(self.sample_rate, self.device, latency=self.latency)
            ),
            self.device,
            "speaker",
        )
        self._stream = stream
        open_audio(sd, stream.start, self.device, "speaker")
        describe_stream(sd, stream, "speaker")
        self.output_latency_s = _stream_latency_s(self._stream)
        if self._aec is not None:
            self._aec.output_latency_s = self.output_latency_s

    def write(self, chunk: bytes) -> None:
        """Play PCM in short slices, tapping far-end before each blocking write."""
        # Writes run on a worker thread, so finish() may clear the stream
        # between slices. Hold the stream this write started with.
        stream = self._stream
        if not chunk or stream is None:
            return
        data = self._odd + chunk
        self._odd = b""
        if len(data) % SAMPLE_BYTES:
            self._odd = data[-1:]
            data = data[:-1]
        step = dac_slice_bytes(self.sample_rate)
        # How long the device was left without a new chunk: audio that arrived late.
        arrived = time.perf_counter()
        self._chunk_idle_ms = (arrived - self._wrote_at) * 1000 if self._wrote_at else 0.0
        for raw in iter_pcm_slices(data, step):
            if self._stream is not stream or (self._cancel is not None and self._cancel.is_set()):
                self._odd = b""
                return
            piece = raw if self._duck is None else self._duck.apply(raw, self.sample_rate)
            if self._reply_mark is not None and self._line is None:
                # The slice is heard only after what the device buffer already holds.
                seconds = len(piece) / SAMPLE_BYTES / self.sample_rate
                self._reply_mark.note(seconds + self.output_latency_s)
            # PortAudio reports True when the device ran dry before this write,
            # which plays as a click or a gap.
            before = time.perf_counter()
            if self._line is not None:
                # The line mixes room tone under the slice and taps the mix for the AEC.
                queued, underflowed = self._line.write_reply(piece)
                if not queued:  # a cut came first: the slice is never heard
                    self._odd = b""
                    return
            else:
                # Tap before the blocking DAC write so AEC has far-end while this slice plays.
                if self._aec is not None:
                    self._aec.tap_playback(piece, self.sample_rate)
                underflowed = stream.write(piece)
            took_ms = (time.perf_counter() - before) * 1000
            if underflowed:
                # chunk_wait is how long since the last slice when this chunk came in, in_python
                # how long this thread spent between two writes, and write how long this write
                # call took, which includes waiting to get the GIL back after it.
                self._log_underrun(before, took_ms)
            self._wrote_at = time.perf_counter()
            self._count(piece)
            if self._tap.feed(piece) and self._on_played is not None:
                played_s = self.bytes_played() / (self.sample_rate * SAMPLE_BYTES)
                self._on_played(played_s - self.output_latency_s)

    def _log_underrun(self, before: float, took_ms: float) -> None:
        # chunk_wait is how long since the last slice when this chunk came in, in_python
        # how long this thread spent between two writes, and write how long this write
        # call took, which includes waiting to get the GIL back after it. On the room-tone
        # line the device is fed by a callback, which pads with silence while no reply is
        # queued: it ran dry only because the callback itself ran late.
        in_python_ms = (before - self._wrote_at) * 1000 if self._wrote_at else 0.0
        if self._line is not None:
            reason, detail = "callback_late", " " + self._line.take_timing()
        else:
            reason, detail = _underrun_reason(self._chunk_idle_ms, in_python_ms, self._played), ""
        self._underruns[reason] = self._underruns.get(reason, 0) + 1
        debug(
            "tts.underrun reason={} after {} kB played "
            "(chunk_wait {:.0f} ms, in_python {:.0f} ms, write {:.0f} ms){}",
            reason,
            self._played // 1000,
            self._chunk_idle_ms,
            in_python_ms,
            took_ms,
            detail,
        )

    def bytes_played(self) -> int:
        """Bytes of the reply that reached the device: on the line, what it has played.

        Returns
        -------
        int
            Bytes written to the device, or on the room-tone line, taken from the queue by
            its callback, so a slice still queued or dropped by a cut is not counted.
        """
        if self._line is not None:
            return self._line.played_bytes
        return super().bytes_played()

    def finish(self, *, kill: bool = False) -> None:
        """Stop or abort the PortAudio stream and close it, or end the reply on the line."""
        self._odd = b""
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        if self._underruns:
            debug(
                "tts.delivery underruns={} {}",
                sum(self._underruns.values()),
                " ".join(f"{reason}={n}" for reason, n in sorted(self._underruns.items())),
            )
        if self._line is not None:
            # The line stays open for the session; only this reply ends.
            self._line.end_reply(kill=kill)
            return
        with contextlib.suppress(Exception):
            if kill:
                stream.abort()
            else:
                stream.stop()
        with contextlib.suppress(Exception):
            stream.close()
        if self._aec is not None:
            self._aec.clear()


# A chunk that came this long after the last slice was written is late from Fish; this
# long between two writes in this thread means Python was busy elsewhere (the GIL, GC).
_STARVED_MS: Final = 60.0
_STALL_MS: Final = 40.0


def _underrun_reason(chunk_wait_ms: float, in_python_ms: float, played_bytes: int = 1) -> str:
    """Say why the speaker ran dry, the way the Animates client names it.

    Returns
    -------
    str
        ``start_gap`` when nothing of the reply had played yet (the device starting up),
        ``audio_starved`` when the audio came late, ``python_stall`` when this thread was
        held up between writes, else ``device`` (the buffer is too small for the machine).
    """
    if played_bytes == 0:
        return "start_gap"
    if chunk_wait_ms >= _STARVED_MS:
        return "audio_starved"
    if in_python_ms >= _STALL_MS:
        return "python_stall"
    return "device"


def _stream_latency_s(stream: Any) -> float:
    # sounddevice reports one float for a stream. Some builds report a pair.
    latency = getattr(stream, "latency", 0.0)
    if isinstance(latency, (tuple, list)):
        latency = latency[-1] if latency else 0.0
    try:
        value = float(latency)
    except (TypeError, ValueError):
        return 0.0
    return value if value > 0 else 0.0


def _reap(proc: subprocess.Popen[bytes], *, timeout: float) -> None:
    with contextlib.suppress(Exception):
        proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=timeout)


class MpvSink(_Played):
    """Optional mp3 stdin player. Not required on PATH for other sinks.

    Parameters
    ----------
    cancel : threading.Event or None, optional
        Set by a stop or barge-in. While ``finish`` waits for mpv to drain its buffer,
        setting it kills the player instead of letting the buffered audio play out.
    """

    audio_format: AudioFormat = "mp3"

    def __init__(self, cancel: threading.Event | None = None) -> None:
        super().__init__()
        self.proc: subprocess.Popen[bytes] | None = None
        self._cancel = cancel

    def start(self) -> None:
        """Kill any previous mpv and start a new stdin player."""
        self.finish(kill=True)
        self._reset_played()
        mpv = shutil.which("mpv")
        if mpv is None:
            raise FileNotFoundError(
                "mpv is not on PATH. Install mpv or pick another sink with --playback."
            )
        # A fixed argument list with the resolved binary and no shell.
        self.proc = subprocess.Popen(  # noqa: S603
            [
                mpv,
                "--no-terminal",
                "--really-quiet",
                f"--audio-buffer={_MPV_BUFFER_S}",
                "--demuxer-lavf-format=mp3",
                "-",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write(self, chunk: bytes) -> None:
        """Write one mp3 chunk to mpv stdin."""
        if not self.proc or not self.proc.stdin or not chunk:
            return
        try:
            self.proc.stdin.write(chunk)
            self.proc.stdin.flush()
            self._count(chunk)
        except BrokenPipeError:
            pass

    def finish(self, *, kill: bool = False) -> None:
        """Close mpv stdin, or kill the process on barge-in."""
        proc = self.proc
        if proc is None:
            return
        # Closing stdin is EOF. mpv would play the buffered mp3 before exit.
        # Barge-in has to kill the process while the pipe is still open.
        if kill:
            _reap(proc, timeout=_MPV_KILL_S)
            self.proc = None
            return
        with contextlib.suppress(Exception):
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        deadline = time.monotonic() + _MPV_WAIT_S
        while True:
            # A stop that lands while mpv drains must still silence it.
            if self._cancel is not None and self._cancel.is_set():
                _reap(proc, timeout=_MPV_KILL_S)
                break
            try:
                proc.wait(timeout=_MPV_POLL_S)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    _reap(proc, timeout=_MPV_KILL_S)
                    break
        self.proc = None


def duplex_playback_problem(name: str) -> str | None:
    """Why this sink cannot play a duplex reply. None means it can."""
    kind = parse_playback(name)
    if kind is None:
        return f"unknown playback sink {name!r}"
    if kind is PlaybackKind.FILE:
        return "file playback needs a path"
    if kind is PlaybackKind.MPV and shutil.which("mpv") is None:
        return "mpv is not on PATH"
    return None


def sink_output_latency(sink: PlaybackSink) -> float:
    """Return the seconds of audio ``sink`` holds before they are heard.

    Parameters
    ----------
    sink : PlaybackSink
        Any sink. ``SounddeviceSink`` reports its device buffer; the others hold nothing.

    Returns
    -------
    float
        The sink's ``output_latency_s``, or 0 when it has none.
    """
    declared: object = getattr(sink, "output_latency_s", 0.0)
    return float(declared) if isinstance(declared, int | float) else 0.0


def sink_format(sink: PlaybackSink) -> AudioFormat:
    """Return the audio format ``sink`` takes, which Fish is asked for.

    Parameters
    ----------
    sink : PlaybackSink
        Any sink. A shipped one declares ``audio_format``: ``mp3`` for mpv, and ``pcm``
        for sounddevice, file and stdout.

    Returns
    -------
    AudioFormat
        The sink's ``audio_format``, or ``"pcm"`` when it has none.

    Raises
    ------
    ValueError
        ``audio_format`` is set to something Fish does not send.
    """
    declared: object = getattr(sink, "audio_format", "pcm")
    for known in _AUDIO_FORMATS:
        if declared == known:
            return known
    names = ", ".join(_AUDIO_FORMATS)
    raise ValueError(f"sink audio_format {declared!r} is not one of {names}")


def make_sink(
    name: str,
    *,
    path: Path | None = None,
    sample_rate: int = _DEFAULT_RATE,
    device: str | int | None = None,
    cancel: threading.Event | None = None,
    aec: EchoCanceller | None = None,
    latency: str = "low",
    on_played: Callable[[float], None] | None = None,
    duck: Duck | None = None,
    reply_mark: ReplyMark | None = None,
    line: SpeakerLine | None = None,
) -> PlaybackSink:
    """Build the sink named by ``FISH_VOICE_PLAYBACK`` or ``--playback``.

    Parameters
    ----------
    name : str
        A ``PlaybackKind`` value, such as ``sounddevice``, ``file``, ``stdout`` or ``mpv``.
    path : Path or None, optional
        Required for ``file``.
    sample_rate : int, optional
        PCM rate. Ignored by mpv, which receives MP3.
    device : str or int or None, optional
        PortAudio device.
    cancel : threading.Event or None, optional
        Passed to the sounddevice and mpv sinks so a barge-in or stop can cut playback.
    aec : EchoCanceller or None, optional
        Far-end tap filled by the sounddevice sink.
    latency : str, optional
        The sounddevice sink's buffer size, ``low`` or ``high``.
    on_played : Callable or None, optional
        Passed to the sounddevice sink, which says through it how many seconds of the turn
        have been heard. The other sinks ignore it.
    duck : Duck or None, optional
        Passed to the sounddevice sink, which lowers a reply while speech over it is
        judged. The other sinks ignore it.
    reply_mark : ReplyMark or None, optional
        Passed to the sounddevice sink, which marks each reply slice it plays on it, for
        barge-in to read. The other sinks ignore it.
    line : SpeakerLine or None, optional
        The session's open speaker line, with room tone. Passed to the sounddevice sink,
        which plays through it. The other sinks ignore it.

    Returns
    -------
    PlaybackSink
        The concrete sink.

    Raises
    ------
    ValueError
        ``file`` without ``path``, or a name this function does not know.
    """
    kind = parse_playback(name)
    if kind is PlaybackKind.FILE:
        if path is None:
            raise ValueError("file sink requires path")
        return FileSink(path, sample_rate=sample_rate, wav=path.suffix.lower() == ".wav")
    if kind is PlaybackKind.STDOUT:
        return StdoutSink()
    if kind is PlaybackKind.MPV:
        return MpvSink(cancel=cancel)
    if kind is not None and kind.is_speaker:
        return SounddeviceSink(
            sample_rate=sample_rate,
            device=device,
            cancel=cancel,
            aec=aec,
            latency=latency,
            on_played=on_played,
            duck=duck,
            reply_mark=reply_mark,
            line=line,
        )
    raise ValueError(f"unknown playback sink {name!r}")


def open_speaker_line(
    tune: RoomToneTune,
    *,
    sample_rate: int,
    device: str | int | None = None,
    latency: str = "low",
    aec: EchoCanceller | None = None,
) -> SpeakerLine:
    """Build the session's speaker line with room tone. ``open`` (or ``with``) opens it.

    Parameters
    ----------
    tune : RoomToneTune
        The bed's level, shape and optional recording.
    sample_rate : int
        PCM rate of the line and of every reply played through it.
    device : str or int or None, optional
        PortAudio device. The host default when None.
    latency : str, optional
        The output buffer size, ``low`` or ``high``.
    aec : EchoCanceller or None, optional
        Told everything the line plays, the bed included.

    Returns
    -------
    SpeakerLine
        The line, not yet open.
    """
    rate = wav_rate(sample_rate)

    def open_stream(callback: Callable[..., None]) -> Any:
        sd = load_sounddevice()
        kwargs = pcm_stream_kwargs(rate, device, latency=latency)
        stream = open_audio(
            sd, lambda: sd.RawOutputStream(callback=callback, **kwargs), device, "speaker"
        )
        try:
            open_audio(sd, stream.start, device, "speaker")
            describe_stream(sd, stream, "speaker")
        except BaseException:
            with contextlib.suppress(Exception):
                stream.close()  # never hold the device after a failed start
            raise
        return stream

    return SpeakerLine(open_stream, RoomTone(tune, rate), aec=aec, latency_of=_stream_latency_s)
