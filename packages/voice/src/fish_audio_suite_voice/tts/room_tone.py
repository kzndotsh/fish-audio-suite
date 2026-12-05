"""A quiet bed of room sound under the whole call, so a pause never drops to digital silence.

A real call is never silent: an open mic always carries a little room. Between Fish's
sentences and between replies the speaker otherwise plays true zeros, which sounds like
the line dropped. ``RoomTone`` makes an endless, steady, wideband bed of soft room air (not
telephone hiss) at a set level, or loops a recording, and hands it out a slice at a time.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from fish_audio_suite_kit import MS_PER_S
from fish_audio_suite_voice.capture.pcm import SAMPLE_DTYPE
from fish_audio_suite_voice.capture.portaudio import load_sounddevice
from fish_audio_suite_voice.tts.tune import RoomToneTune

__all__ = [
    "RoomTone",
    "level_rms",
    "mix",
    "record_room_tone",
]

_FULL_SCALE: Final = 32767.0
_DB_PER_DECADE: Final = 20.0
# The generated bed is one loop this long. Built in the frequency domain, it is periodic,
# so it repeats with no seam.
_LOOP_S: Final = 8.0
# Shaped on a measured quiet room: nothing under 80 Hz (rumble and hum are not room tone),
# a gentle fall of about 2.4 dB an octave, steeper above the corner, over a faint flat hiss
# like a mic's own noise.
_LOW_HZ: Final = 80.0
_HIGH_HZ: Final = 22_050.0
_TILT: Final = 0.8  # power falls as f ** -0.8: 2.4 dB an octave
_DARK_HZ: Final = 1_200.0
# The hiss floor's power, under the bed's power at _FLOOR_REF_HZ.
_FLOOR_DB: Final = -33.0
_FLOOR_REF_HZ: Final = 125.0
# Mains hum: the grid's frequency and its first harmonics, cut from a recording.
_MAINS_HZ: Final = (50.0, 60.0)
_HUM_HARMONICS: Final = 5
_HUM_WIDTH_HZ: Final = 3.0
# Frames for cutting rumble and hum from a recording: long enough to resolve the hum
# (1.3 Hz bins at 44.1 kHz).
_FILTER_FRAME: Final = 32_768
# How much the level wanders, and how slowly, so it never sounds like static. One cycle
# per loop keeps the loop seamless.
_DRIFT_DEPTH: Final = 0.12
# A recording may hold digital silence this long at most: longer plays as a dropout.
_MAX_GAP_S: Final = 0.05
# A recording's loop point is crossfaded over this long.
_SEAM_MS: Final = 50.0
# How fast the level follows a change: the speaking lift is quick, the long-gap dip slow.
_LIFT_RAMP_S: Final = 0.1
_DIP_RAMP_S: Final = 1.0
_FADE_S: Final = 0.3
_SEED: Final = 20_261_205


def level_rms(level_db: float) -> float:
    """Return the 16-bit RMS of a bed at ``level_db`` dB below full scale.

    Parameters
    ----------
    level_db : float
        Level in dBFS, such as -50.

    Returns
    -------
    float
        RMS in 16-bit sample units, comparable with the barge floor.

    Examples
    --------
    >>> round(level_rms(-50.0))
    104
    """
    return _FULL_SCALE * 10 ** (level_db / _DB_PER_DECADE)


def _db_gain(db: float) -> float:
    return 10 ** (db / _DB_PER_DECADE)


def _generated(sample_rate: int) -> NDArray[np.float64]:
    """Make one seamless loop of pink-leaning, band-limited room air with a slow drift, RMS 1."""
    size = round(sample_rate * _LOOP_S)
    rng = np.random.default_rng(_SEED)
    spectrum = rng.normal(size=size // 2 + 1) + 1j * rng.normal(size=size // 2 + 1)
    freqs = np.fft.rfftfreq(size, 1 / sample_rate)
    power = np.zeros_like(freqs)
    band = (freqs >= _LOW_HZ) & (freqs <= min(_HIGH_HZ, sample_rate / 2))
    # A gentle tilt, a roll-off that steepens above the corner, and a flat floor under it.
    room = freqs[band] ** -_TILT / (1 + (freqs[band] / _DARK_HZ) ** 2)
    ref = _FLOOR_REF_HZ**-_TILT / (1 + (_FLOOR_REF_HZ / _DARK_HZ) ** 2)
    power[band] = room + ref * 10 ** (_FLOOR_DB / 10)
    shape = np.sqrt(power)
    bed = np.fft.irfft(spectrum * shape, n=size)
    drift = 1 + _DRIFT_DEPTH * np.sin(2 * np.pi * np.arange(size) / size)
    bed *= drift
    return bed / np.sqrt(np.mean(bed**2))


def _room_band(samples: NDArray[np.float64], sample_rate: int) -> NDArray[np.float64]:
    """Keep the room: cut everything under 80 Hz and the mains hum above it.

    A quiet room recorded at a desk is often mostly rumble (a fan, the building) and hum,
    which is most of its energy but none of what makes it sound like a room. Left in, the
    level is set by the rumble and the audible room plays tens of dB too quietly. The cut is
    made frame by frame with windowed overlap-add, so a loud tone that does not fit the
    recording's length leaves no smear behind it.
    """
    size = _FILTER_FRAME
    hop = size // 2
    # The square root of a periodic Hann window, used on the way in and out, sums to one.
    window = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size))
    freqs = np.fft.rfftfreq(size, 1 / sample_rate)
    keep = freqs >= _LOW_HZ
    for mains in _MAINS_HZ:
        for harmonic in range(2, _HUM_HARMONICS + 1):
            keep &= np.abs(freqs - mains * harmonic) >= _HUM_WIDTH_HZ
    padded = np.concatenate([np.zeros(size), samples - samples.mean(), np.zeros(size)])
    out = np.zeros_like(padded)
    for at in range(0, padded.size - size + 1, hop):
        frame = np.fft.rfft(padded[at : at + size] * window) * keep
        out[at : at + size] += np.fft.irfft(frame, n=size) * window
    return out[size : size + samples.size]


def _refuse_gaps(samples: NDArray[np.float64], sample_rate: int, path: Path) -> None:
    """Refuse a recording with a stretch of digital silence, which would play as a dropout."""
    silent = np.concatenate([[False], samples == 0, [False]])
    edges = np.flatnonzero(np.diff(silent.astype(np.int8)))
    longest = int((edges[1::2] - edges[::2]).max()) if edges.size else 0
    if longest > sample_rate * _MAX_GAP_S:
        msg = f"{path} has {longest / sample_rate:.1f} s of digital silence; record the room again"
        raise ValueError(msg)


def _recorded(path: Path, sample_rate: int) -> NDArray[np.float64]:
    """Load a recording as mono at ``sample_rate``, crossfade its loop point, scale to RMS 1."""
    with wave.open(str(path.expanduser()), "rb") as wav:
        if wav.getsampwidth() != 2:
            msg = f"{path} must be 16-bit PCM"
            raise ValueError(msg)
        channels = wav.getnchannels()
        rate = wav.getframerate()
        raw = np.frombuffer(wav.readframes(wav.getnframes()), dtype=SAMPLE_DTYPE)
    samples = raw.astype(np.float64).reshape(-1, channels).mean(axis=1)
    if rate != sample_rate and samples.size:
        target = round(samples.size * sample_rate / rate)
        samples = np.interp(
            np.linspace(0, samples.size, target, endpoint=False), np.arange(samples.size), samples
        )
    _refuse_gaps(samples, sample_rate, path)
    samples = _room_band(samples, sample_rate)
    seam = round(sample_rate * _SEAM_MS / MS_PER_S)
    if samples.size <= 2 * seam:
        msg = f"{path} is too short to loop"
        raise ValueError(msg)
    # Blend the end into the start, then drop the end: the loop runs on without a step.
    ramp = np.linspace(0.0, 1.0, seam, endpoint=False)
    head = samples[:seam] * ramp + samples[-seam:] * (1 - ramp)
    looped = np.concatenate([head, samples[seam:-seam]])
    rms = np.sqrt(np.mean(looped**2))
    if rms == 0:
        msg = f"{path} is silent"
        raise ValueError(msg)
    return looped / rms


class RoomTone:
    """An endless bed of room sound, handed out a slice at a time.

    Parameters
    ----------
    tune : RoomToneTune
        Level, the optional speaking lift and long-gap dip, and an optional recording.
    sample_rate : int
        Rate of the slices it hands out.

    Notes
    -----
    The level is steady by default. The speaking lift raises it while a reply plays, and
    the long-gap dip lowers it after ``dip_after_s`` with no reply, each ramped so it never
    steps. ``fade_in`` and ``fade_out`` ramp it from and to silence on an equal-power
    curve, for the start and end of the session. One instance belongs to one output and is used from one thread.
    """

    def __init__(self, tune: RoomToneTune, sample_rate: int) -> None:
        self.tune = tune
        self.sample_rate = sample_rate
        loop = _recorded(Path(tune.file), sample_rate) if tune.file else _generated(sample_rate)
        self._loop = loop * level_rms(tune.level_db)
        self._at = 0
        self._fade = 0.0  # fade position, 0 silent to 1 full, eased equal-power when applied
        self._fading_in = False
        self._level = 1.0  # the lift or dip, as a gain on the bed
        self._idle_s = 0.0

    def fade_in(self) -> None:
        """Rise from silence over about 0.3 s, as when the call opens."""
        self._fading_in = True

    def fade_out(self) -> None:
        """Sink to silence over about 0.3 s, as when the call ends."""
        self._fading_in = False

    @property
    def silent(self) -> bool:
        """Whether it has faded all the way out and hands out zeros."""
        return not self._fading_in and self._fade == 0.0

    def _level_target(self, reply_playing: bool) -> tuple[float, float]:
        if reply_playing:
            return _db_gain(self.tune.lift_db), _LIFT_RAMP_S
        if self.tune.dip_db > 0 and self._idle_s >= self.tune.dip_after_s:
            return _db_gain(-self.tune.dip_db), _DIP_RAMP_S
        # Back from a lift or a dip as quickly as the lift, so a reply never starts in a dip.
        return 1.0, _LIFT_RAMP_S

    def next(self, count: int, *, reply_playing: bool = False) -> NDArray[np.float64]:
        """Return the next ``count`` samples of the bed, at its current gain.

        Parameters
        ----------
        count : int
            Samples to hand out.
        reply_playing : bool, optional
            Whether a reply plays over this slice, for the speaking lift and the dip.

        Returns
        -------
        numpy.ndarray
            ``count`` float samples in 16-bit units, for the caller to mix.
        """
        if count <= 0:
            return np.zeros(0)
        seconds = count / self.sample_rate
        self._idle_s = 0.0 if reply_playing else self._idle_s + seconds
        idx = (self._at + np.arange(count)) % self._loop.size
        self._at = int((self._at + count) % self._loop.size)
        # The fade moves linearly and is heard through an equal-power curve, so it neither
        # bumps nor dips in loudness on the way.
        fade_to = 1.0 if self._fading_in else 0.0
        fade_step = seconds / _FADE_S
        fade_end = (
            min(fade_to, self._fade + fade_step)
            if fade_to > self._fade
            else max(fade_to, self._fade - fade_step)
        )
        fades = np.sin(np.pi / 2 * np.linspace(self._fade, fade_end, count, endpoint=False))
        self._fade = fade_end
        target, ramp_s = self._level_target(reply_playing)
        # A whole ramp covers the distance from the steady level to the target.
        span = max(abs(target - 1.0), abs(self._level - 1.0), 1e-9)
        delta = seconds / ramp_s * span
        level_end = (
            min(target, self._level + delta)
            if target > self._level
            else max(target, self._level - delta)
        )
        levels = np.linspace(self._level, level_end, count, endpoint=False)
        self._level = level_end
        return self._loop[idx] * fades * levels


def record_room_tone(
    path: Path, *, seconds: float = 30.0, sample_rate: int = 44100, device: str | int | None = None
) -> float:
    """Record the room's own quiet from the mic to a 16-bit mono WAV, for ``FISH_VOICE_ROOM_TONE_FILE``.

    Parameters
    ----------
    path : Path
        Where the WAV is written.
    seconds : float, optional
        How long to record. Film practice is 30 to 60 s of the room with nobody talking.
    sample_rate : int, optional
        Samples per second.
    device : str or int or None, optional
        The PortAudio input device. The host default when None.

    Returns
    -------
    float
        The recording's level in dBFS, so a silent or clipping take can be spotted.
    """
    sd = load_sounddevice()
    frames = round(seconds * sample_rate)
    take = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16", device=device)
    sd.wait()
    samples = np.asarray(take, dtype=SAMPLE_DTYPE).reshape(-1)
    with wave.open(str(path.expanduser()), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
    return _DB_PER_DECADE * float(np.log10(max(rms, 1.0) / _FULL_SCALE))


def mix(reply: bytes, bed: NDArray[np.float64]) -> bytes:
    """Add a bed slice under 16-bit PCM, clipped to full scale.

    Parameters
    ----------
    reply : bytes
        Mono 16-bit PCM. Empty for a slice with no reply.
    bed : numpy.ndarray
        The bed slice, as many samples as ``reply`` holds (or the slice length when empty).

    Returns
    -------
    bytes
        The sum as 16-bit PCM.
    """
    voice = np.frombuffer(reply, dtype=SAMPLE_DTYPE).astype(np.float64) if reply else 0.0
    total = np.rint(bed + voice)
    return np.clip(total, -32768, 32767).astype(SAMPLE_DTYPE).tobytes()
