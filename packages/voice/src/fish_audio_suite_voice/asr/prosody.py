"""Voice cues that a speaker has finished their turn, measured on the mic audio before a pause.

The turn-taking studies agree on three cues that a short check can read from one speaker's
audio, each against that speaker's own voice rather than a fixed number:

- quieter: the last 500 ms is softer than the speaker's average (Gravano and Hirschberg 2011;
  Ekstedt and Skantze 2022 find loudness at least as useful as pitch);
- fading: the loudness falls over the last 300 ms (Raux and Eskenazi 2008, Koiso et al. 1998);
- low pitch: the last 500 ms sits low in the speaker's pitch range (Ferrer et al. 2002: 72%
  of their end-of-utterance decisions used it);
- pitch moves: the pitch falls or rises over the last 300 ms instead of staying flat, since a
  level pitch holds the turn (Gravano and Hirschberg 2011).

The share of those cues present is the judge's answer: the chance a listener takes the turn
grows nearly in step with the number of cues (Gravano and Hirschberg 2011). Stretching the
last word is left out: it marks pauses mid-turn at least as often as ends. The thresholds
are starting points; every raw value is logged so the trial can tune them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fish_audio_suite_voice.capture.pcm import FRAME_MS, SAMPLE_RATE

__all__ = [
    "FrameCues",
    "ProsodyBaseline",
    "ProsodyVerdict",
    "frame_cues",
    "judge_prosody",
]

# The stretch of audio read before a pause, and the shorter one the slopes are taken over.
_WINDOW_FRAMES = math.ceil(500 / FRAME_MS)
_SLOPE_FRAMES = math.ceil(300 / FRAME_MS)
_MIN_SLOPE_POINTS = 4
# A speaker's average is trusted after this much voiced audio, and pitch after this many
# pitched frames: about 3 and 1.5 seconds of speech.
_MIN_VOICED = 100
_MIN_PITCHED = 50
# Pitch is searched between 70 and 400 Hz, and a frame counts as pitched when its
# autocorrelation peak reaches this share of its energy.
_F0_MIN_HZ = 70.0
_F0_MAX_HZ = 400.0
_PERIODIC = 0.45
_FFT = 1024
# Starting thresholds, in the speaker's own standard deviations or per second.
_QUIET_Z = -0.3
_FADE_DB_S = -15.0
_LOW_PITCH_Z = -0.5
_MOVE_ST_S = 10.0


@dataclass(frozen=True, slots=True)
class FrameCues:
    """One mic frame's loudness and pitch."""

    at: float
    voiced: bool
    db: float
    semitones: float | None  # pitch in semitones above 1 Hz, None when not pitched


def frame_cues(frame: bytes, voiced: bool, at: float) -> FrameCues:
    """Measure one 16-bit mono frame.

    Parameters
    ----------
    frame : bytes
        One frame of 16 kHz 16-bit little-endian PCM.
    voiced : bool
        Whether the voice-activity check called it speech.
    at : float
        When it was captured.

    Returns
    -------
    FrameCues
        Its loudness in dB below full scale and, when voiced and periodic, its pitch.

    Examples
    --------
    >>> t = np.arange(480) / 16_000
    >>> tone = (8000 * np.sin(2 * np.pi * 200 * t)).astype("<i2").tobytes()
    >>> cues = frame_cues(tone, True, 0.0)
    >>> round(2 ** (cues.semitones / 12)), round(cues.db)
    (200, -15)
    """
    x = np.frombuffer(frame, dtype="<i2").astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    db = 20 * math.log10(max(rms, 1e-6))
    return FrameCues(at, voiced, db, _semitones(x) if voiced else None)


def _semitones(x: np.ndarray) -> float | None:
    x = x - x.mean()
    spectrum = np.fft.rfft(x, _FFT)
    ac = np.fft.irfft(spectrum * np.conj(spectrum))[: x.size]
    if ac[0] <= 0:
        return None
    lo = int(SAMPLE_RATE / _F0_MAX_HZ)
    hi = min(int(SAMPLE_RATE / _F0_MIN_HZ), x.size - 1)
    lag = lo + int(np.argmax(ac[lo:hi]))
    # Unbiased: a lag sees fewer samples, so its sum is scaled back up before comparing.
    strength = ac[lag] / ac[0] * x.size / (x.size - lag)
    if strength < _PERIODIC:
        return None
    return 12 * math.log2(SAMPLE_RATE / lag)


class _Running:
    """A running mean and standard deviation (Welford)."""

    __slots__ = ("_m2", "count", "mean")

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self._m2: float = 0.0

    def add(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self._m2 += delta * (value - self.mean)

    @property
    def std(self) -> float:
        return math.sqrt(self._m2 / (self.count - 1)) if self.count > 1 else 0.0

    def z(self, value: float) -> float:
        return (value - self.mean) / self.std if self.std > 0 else 0.0


class ProsodyBaseline:
    """The speaker's own loudness and pitch over the session, which each pause is compared to."""

    def __init__(self) -> None:
        self.loudness: _Running = _Running()
        self.pitch: _Running = _Running()

    def add(self, cues: FrameCues) -> None:
        """Count one frame, when it is speech."""
        if not cues.voiced:
            return
        self.loudness.add(cues.db)
        if cues.semitones is not None:
            self.pitch.add(cues.semitones)


@dataclass(frozen=True, slots=True)
class ProsodyVerdict:
    """The cues before one pause: the raw values, and the share of cues present."""

    p_done: float
    measured: int
    present: int
    loud_z: float | None
    fade_db_s: float | None
    pitch_z: float | None
    move_st_s: float | None


def _slope(points: Sequence[tuple[float, float]]) -> float | None:
    if len(points) < _MIN_SLOPE_POINTS:
        return None
    t = np.array([at for at, _ in points])
    v = np.array([value for _, value in points])
    if float(np.ptp(t)) <= 0:
        return None
    return float(np.polyfit(t - t[0], v, 1)[0])


def judge_prosody(
    frames: Sequence[FrameCues], voice_at: float, baseline: ProsodyBaseline
) -> ProsodyVerdict | None:
    """Score the audio that ended at ``voice_at`` against the speaker's own voice.

    Parameters
    ----------
    frames : sequence of FrameCues
        The turn's recent frames, oldest first.
    voice_at : float
        When the last voiced frame before the pause was captured.
    baseline : ProsodyBaseline
        The speaker's voice over the session.

    Returns
    -------
    ProsodyVerdict or None
        None when no cue can be measured yet: too little speech heard this session, or no
        voiced audio before the pause.
    """
    window = [f for f in frames if f.at <= voice_at][-_WINDOW_FRAMES:]
    voiced = [f for f in window if f.voiced]
    if not voiced or baseline.loudness.count < _MIN_VOICED:
        return None
    cues: list[bool] = []
    loud_z = baseline.loudness.z(float(np.mean([f.db for f in voiced])))
    cues.append(loud_z < _QUIET_Z)
    # The slopes take the last 300 ms by time, so a gap in the speech pulls in no older audio.
    since = voice_at - _SLOPE_FRAMES * FRAME_MS / 1000
    fade = _slope([(f.at, f.db) for f in voiced if f.at >= since])
    if fade is not None:
        cues.append(fade < _FADE_DB_S)
    pitch_z = move = None
    pitched = [f for f in voiced if f.semitones is not None]
    if pitched and baseline.pitch.count >= _MIN_PITCHED:
        pitch_z = baseline.pitch.z(float(np.median([f.semitones or 0.0 for f in pitched])))
        cues.append(pitch_z < _LOW_PITCH_Z)
        move = _slope([(f.at, f.semitones or 0.0) for f in pitched if f.at >= since])
        if move is not None:
            cues.append(abs(move) > _MOVE_ST_S)
    present = sum(cues)
    return ProsodyVerdict(present / len(cues), len(cues), present, loud_z, fade, pitch_z, move)
