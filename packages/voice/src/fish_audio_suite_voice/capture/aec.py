"""Mic cleanup through WebRTC's audio processor, from the optional ``aec`` extra.

Every mic frame gets a high-pass filter, automatic gain and noise suppression, and AEC3
while the speaker plays (far-end is speaker PCM, near-end is the mic). A missing extra,
or every stage turned off, returns the mic unchanged, and ``available`` says so.
PipeWire echo-cancel is a host setting, not this module.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Final

import numpy as np

from fish_audio_suite_voice.capture.pcm import (
    SAMPLE_BYTES,
    SAMPLE_RATE,
    MicFrame,
    even_pcm,
    pcm_rms,
)
from fish_audio_suite_voice.config.tune import AecTune
from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.tts.reply_mark import RECENT_S

__all__ = [
    "EchoCanceller",
    "FarEndTap",
    "resample_int16",
]

_FAR_HOLD_S: Final = 2
_FAR_HOLD_SAMPLES: Final = SAMPLE_RATE * _FAR_HOLD_S
# Playback that ended this recently still counts as playing: the reply mark's window.
_FAR_RECENT_S: Final = RECENT_S
# A far-end frame quieter than this has no echo worth cancelling, so the mic frame is
# treated as if nothing played.
_FAR_SILENCE_RMS: Final = 40.0
# A wet mix this close to 1 skips the blend with the raw mic.
_FULL_WET: Final = 0.999
# WebRTC's ns_level for each attenuation step in AecTune.noise_suppression_db.
_NS_LEVELS: Final = {6: 0, 12: 1, 18: 2, 21: 3}


def _realign(buf: bytearray) -> None:
    extra = len(buf) % SAMPLE_BYTES
    if extra:
        del buf[:extra]


_INT16_LO: Final = -32_768
_INT16_HI: Final = 32_767


def _int16_bytes(samples: Any) -> bytes:
    return np.clip(samples, _INT16_LO, _INT16_HI).astype(np.int16).tobytes()


def resample_int16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linearly resample mono int16 PCM. Empty or non-positive rates return empty bytes."""
    if not pcm or src_rate <= 0 or dst_rate <= 0:
        return b""
    aligned = even_pcm(pcm)
    if src_rate == dst_rate:
        return aligned
    samples = np.frombuffer(aligned, dtype=np.int16)
    if samples.size == 0:
        return b""
    n_dst = max(1, round(samples.size * dst_rate / src_rate))
    src_t = np.linspace(0.0, 1.0, samples.size, endpoint=False)
    dst_t = np.linspace(0.0, 1.0, n_dst, endpoint=False)
    out = np.interp(dst_t, src_t, samples.astype(np.float64))
    return _int16_bytes(out)


class FarEndTap:
    """16 kHz int16 ring of what we actually wrote to the DAC."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pcm = bytearray()
        self._playing_until = 0.0

    def clear(self) -> None:
        """Drop stored far-end audio and the playing-until mark."""
        with self._lock:
            self._pcm.clear()
            self._playing_until = 0.0

    def _note_playing(self, duration_s: float) -> None:
        end = time.monotonic() + max(0.0, duration_s)
        self._playing_until = max(self._playing_until, end)

    def mark_playing(self, duration_s: float) -> None:
        """Extend the playing-until mark by this chunk's duration."""
        with self._lock:
            self._note_playing(duration_s)

    def push(self, pcm: bytes, sample_rate: int) -> None:
        """Append resampled far-end PCM and keep only the recent hold window."""
        chunk = resample_int16(pcm, sample_rate, SAMPLE_RATE)
        if not chunk:
            return
        duration_s = len(even_pcm(pcm)) / SAMPLE_BYTES / sample_rate
        with self._lock:
            self._pcm.extend(chunk)
            extra = len(self._pcm) - _FAR_HOLD_SAMPLES * SAMPLE_BYTES
            if extra > 0:
                self._drop_front(extra)
            self._note_playing(duration_s)

    def _drop_front(self, n: int) -> bytes:
        out = bytes(self._pcm[:n])
        del self._pcm[:n]
        _realign(self._pcm)
        return out

    def pop(self, n_bytes: int) -> bytes:
        """Take ``n_bytes`` from the front, or empty bytes when the ring is shorter."""
        if n_bytes <= 0:
            return b""
        with self._lock:
            if len(self._pcm) < n_bytes:
                return b""
            return self._drop_front(n_bytes)

    def keep_last(self, seconds: float) -> None:
        """Drop all but the newest ``seconds`` of far-end audio.

        Parameters
        ----------
        seconds : float
            Audio to keep, at the 16 kHz far-end rate.
        """
        keep = max(0, int(seconds * SAMPLE_RATE)) * SAMPLE_BYTES
        with self._lock:
            extra = len(self._pcm) - keep
            if extra > 0:
                self._drop_front(extra)

    def playing_recently(self, window_s: float = _FAR_RECENT_S) -> bool:
        """Return whether playback ended inside the recent window."""
        return time.monotonic() < (self._playing_until + window_s)


# ``align`` keeps the output latency, at least this much, plus the margin.
_ALIGN_MIN_S: Final = 0.06
_ALIGN_MARGIN_S: Final = 0.06
_DEFAULT_OUTPUT_LATENCY_S: Final = 0.0


class EchoCanceller:
    """One session's mic cleanup: the far-end tap, WebRTC's processor and its settings.

    Parameters
    ----------
    tune : AecTune or None, optional
        Mic cleanup settings. None uses the defaults, every stage on.
        ``AecTune.off()`` leaves the mic untouched.

    Notes
    -----
    The processor loads on first use. A missing ``pywebrtc-audio`` package, or a
    processor that fails to start, is remembered for this instance and the mic
    passes through unchanged.
    """

    def __init__(self, tune: AecTune | None = None) -> None:
        self.tune: AecTune = tune or AecTune()
        self.tap: FarEndTap = FarEndTap()
        self.output_latency_s: float = _DEFAULT_OUTPUT_LATENCY_S
        self._proc: Any = None
        # With ``AecTune.unprocessed_turn_audio``, gain and noise suppression run in a second
        # processor after the first one's echo cancellation, so both versions exist.
        self._level: Any = None
        self._tried = False
        self._lock = threading.Lock()

    def load(self) -> Any | None:
        """Load the processor once.

        Returns
        -------
        Any or None
            The processor, or None when every stage is off, the extra is missing or
            the processor failed to start.
        """
        tune = self.tune
        if not (tune.enabled or tune.auto_gain or tune.noise_suppression_db):
            return None
        with self._lock:
            if self._tried:
                return self._proc
            self._tried = True
            try:
                from pywebrtc_audio import AudioProcessor
            except ImportError:
                debug("aec.skip extra pywebrtc-audio not installed")
                return None
            split = self._splits()
            try:
                self._proc = self._build(AudioProcessor, level=not split)
                self._level = self._build_level(AudioProcessor) if split else None
            except Exception as exc:  # noqa: BLE001 - native processor boundary; the mic passes through raw
                debug("aec.fail could not start the audio processor: {}", exc)
                self._proc = self._level = None
                return None
            debug(
                "aec.on 16k echo={} wet={} agc={} noise_db={} unprocessed_turn_audio={}",
                tune.enabled,
                tune.wet,
                tune.auto_gain,
                tune.noise_suppression_db,
                split,
            )
            return self._proc

    def _splits(self) -> bool:
        """Return whether frames carry a version before gain and noise suppression."""
        tune = self.tune
        return tune.unprocessed_turn_audio and (tune.auto_gain or tune.noise_suppression_db > 0)

    def _build(self, processor: Any, *, level: bool) -> Any:
        tune = self.tune
        return processor(
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            echo_cancellation=tune.enabled,
            noise_suppression=level and tune.noise_suppression_db > 0,
            ns_level=_NS_LEVELS.get(tune.noise_suppression_db, 0),
            high_pass_filter=True,
            auto_gain_control=level and tune.auto_gain,
            # ``align`` trims the far-end ring to the speaker's latency instead.
            stream_delay_ms=0,
        )

    def _build_level(self, processor: Any) -> Any:
        tune = self.tune
        return processor(
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            noise_suppression=tune.noise_suppression_db > 0,
            ns_level=_NS_LEVELS.get(tune.noise_suppression_db, 0),
            auto_gain_control=tune.auto_gain,
        )

    def available(self) -> bool:
        """Return whether echo cancellation is on and the processor loaded."""
        return self.tune.enabled and self.load() is not None

    def tap_playback(self, pcm: bytes, sample_rate: int) -> None:
        """Record speaker PCM as far-end, or only the playing mark when echo cancellation is off.

        Parameters
        ----------
        pcm : bytes
            Mono int16 PCM about to reach the speaker.
        sample_rate : int
            Rate of ``pcm``.
        """
        if self.tune.enabled:
            self.tap.push(pcm, sample_rate)
        elif sample_rate > 0:
            self.tap.mark_playing(len(even_pcm(pcm)) / SAMPLE_BYTES / sample_rate)

    def clear(self) -> None:
        """Drop stored far-end audio."""
        self.tap.clear()

    def far_end_playing(self, window_s: float = _FAR_RECENT_S) -> bool:
        """Return whether the speaker was still playing inside ``window_s``."""
        return self.tap.playing_recently(window_s)

    def align(self) -> None:
        """Keep only far-end audio that is about to be heard.

        Notes
        -----
        The sink pushes PCM when it hands it to PortAudio. It reaches the air
        ``output_latency_s`` later. Call this when the mic starts being read
        while the speaker has been playing for a while: without it the reference
        would trail the mic by that time for the rest of the reply.
        """
        keep_s = max(self.output_latency_s, _ALIGN_MIN_S) + _ALIGN_MARGIN_S
        self.tap.keep_last(keep_s)

    def clean(self, near: bytes) -> bytes:
        """Run one mic frame through the processor, cancelling echo while the speaker plays.

        Parameters
        ----------
        near : bytes
            One 16 kHz int16 mic frame.

        Returns
        -------
        bytes
            The processed frame, or ``near`` when every stage is off, the extra is
            missing, or the processor failed. With ``AecTune.unprocessed_turn_audio``
            and gain or noise suppression on, a ``MicFrame`` that also carries the
            frame before gain and noise suppression.

        Notes
        -----
        Gain and noise suppression run on every frame, so their estimates follow the
        room between replies. AEC3 needs a far-end frame every time, so silence stands
        in while nothing plays. ``AecTune.wet`` mixes the raw mic back in only while the
        speaker plays. Split, gain and noise suppression run on the echo-cancelled and
        mixed frame, so the processed frame stays close to the one-processor chain.
        """
        echoless = self._cancel_echo(near)
        level = self._level
        if level is None or echoless is near:
            return echoless
        try:
            leveled = np.asarray(level.process(np.frombuffer(echoless, dtype=np.int16)))
        except Exception as exc:  # noqa: BLE001 - native processor boundary, the frame stays unlevelled
            debug("aec.fail level {}", exc)
            return echoless
        if leveled.size != len(echoless) // SAMPLE_BYTES:
            debug("aec.fail level shape {}", leveled.shape)
            return echoless
        return MicFrame(_int16_bytes(leveled), echoless)

    def _cancel_echo(self, near: bytes) -> bytes:
        """Run the first processor and the wet mix: the whole chain, or echo only when split."""
        proc = self.load()
        if proc is None or len(near) < SAMPLE_BYTES:
            return near
        near_a = np.frombuffer(near, dtype=np.int16)
        far = self.tap.pop(len(near)) if self.tune.enabled else b""
        far_a = np.frombuffer(far, dtype=np.int16) if far else None
        echo = far_a is not None and far_a.size == near_a.size and pcm_rms(far) >= _FAR_SILENCE_RMS
        if self.tune.enabled and not echo:
            far_a = np.zeros_like(near_a)
        try:
            clean = proc.process(near_a, far_a) if self.tune.enabled else proc.process(near_a)
        except Exception as exc:  # noqa: BLE001 - native processor boundary, any failure falls back to the raw mic
            debug("aec.fail {}", exc)
            return near
        clean_a = np.asarray(clean)
        # A short or wide result would change the mic frame size and break VAD.
        if clean_a.shape != near_a.shape:
            debug("aec.fail shape {} != {}", clean_a.shape, near_a.shape)
            return near
        wet = min(1.0, max(0.0, self.tune.wet))
        if not echo or wet >= _FULL_WET:
            return _int16_bytes(clean_a)
        mixed = (1.0 - wet) * near_a.astype(np.float32) + wet * clean_a.astype(np.float32)
        return _int16_bytes(mixed)
