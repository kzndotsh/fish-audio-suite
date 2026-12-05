"""Make a reply sound like a person on a VoIP call, not a dry studio recording.

Fish's voice is clean and placeless. Someone on Discord, Zoom or FaceTime sounds like they are
somewhere: a little of their room, the gentle leveling call apps apply, and no rumble under
the voice. ``CallCharacter`` adds those, lightly, to the reply as it streams. It never
narrows the voice to a telephone band and adds no codec damage: the voice stays wideband.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from fish_audio_suite_kit import MS_PER_S
from fish_audio_suite_voice.capture.pcm import SAMPLE_DTYPE
from fish_audio_suite_voice.tts.tune import CallCharacterAmount

__all__ = [
    "CallCharacter",
]

# Rumble under the voice that a call app's mic chain removes.
_HIGH_PASS_HZ: Final = 80.0
# Early reflections of a small room: (delay ms, level dB below the voice). Sparse and short,
# so the voice sounds placed without a reverb tail.
_REFLECTIONS: Final = ((3.1, -14.0), (5.3, -16.0), (8.9, -19.0), (13.7, -22.0), (19.6, -26.0))
# The compressor's envelope follows the voice in blocks this long.
_BLOCK_MS: Final = 5.0
_ATTACK_MS: Final = 10.0
_RELEASE_MS: Final = 150.0
# The recurrence of the high-pass runs in blocks this long, so it stays numerically safe.
_HP_BLOCK: Final = 256
_FULL_SCALE: Final = 32767.0
# A typical speech level, for the make-up gain.
_SPEECH_DB: Final = -18.0
# Below this a block is silence, and does not seed the envelope.
_VOICED_DB: Final = -70.0
_DB: Final = 20.0


@dataclass(frozen=True, slots=True)
class _Amount:
    room_db: float  # added to every reflection level
    threshold_db: float  # where the compressor starts, in dBFS
    ratio: float
    knee_db: float


_AMOUNTS: Final[dict[CallCharacterAmount, _Amount]] = {
    "light": _Amount(room_db=-6.0, threshold_db=-24.0, ratio=1.6, knee_db=10.0),
    "medium": _Amount(room_db=-3.0, threshold_db=-26.0, ratio=2.0, knee_db=8.0),
    # A step past medium, not a leap: at 0 dB room and 2.6:1 it sounded overdone on a call.
    "strong": _Amount(room_db=-2.0, threshold_db=-27.0, ratio=2.3, knee_db=7.0),
}


def _gain_db(level_db: NDArray[np.float64], amount: _Amount) -> NDArray[np.float64]:
    """Soft-knee downward compression: the gain, in dB, for each envelope level."""
    over = level_db - amount.threshold_db
    half = amount.knee_db / 2
    slope = 1 / amount.ratio - 1
    gain = np.where(over > half, slope * over, 0.0)
    knee = (over > -half) & (over <= half)
    return np.where(knee, slope * (over + half) ** 2 / (2 * amount.knee_db), gain)


class CallCharacter:
    """Give a streamed reply a small room, call-app leveling and no rumble.

    Parameters
    ----------
    sample_rate : int
        Samples per second of the 16-bit mono PCM.
    amount : {"light", "medium", "strong"}
        How much: the room's level, and how hard the voice is leveled.

    Notes
    -----
    One instance handles one reply, chunk by chunk, and keeps its filter, reflection and
    level state between chunks, so a chunk boundary never clicks. ``finish`` returns the
    reflections' last few milliseconds after the voice ends. The output keeps the input's
    length chunk by chunk, and adds no delay.
    """

    def __init__(self, sample_rate: int, amount: CallCharacterAmount) -> None:
        if amount == "off":
            msg = "CallCharacter needs an amount; leave it out for off"
            raise ValueError(msg)
        self.sample_rate = sample_rate
        self._amount = _AMOUNTS[amount]
        self._a = 1 / (1 + 2 * np.pi * _HIGH_PASS_HZ / sample_rate)  # one-pole high-pass
        self._hp_x = 0.0
        self._hp_y = 0.0
        self._delays = np.array([round(sample_rate * ms / MS_PER_S) for ms, _ in _REFLECTIONS])
        self._gains = np.array(
            [10 ** ((db + self._amount.room_db) / _DB) for _, db in _REFLECTIONS]
        )
        self._history = np.zeros(int(self._delays.max()))
        self._odd = b""  # a trailing odd byte, held for the next chunk
        self._block = max(1, round(sample_rate * _BLOCK_MS / MS_PER_S))
        self._attack = float(np.exp(-_BLOCK_MS / _ATTACK_MS))
        self._release = float(np.exp(-_BLOCK_MS / _RELEASE_MS))
        # Seeded from the first voiced block, so a loud start is leveled at once instead of
        # climbing from silence over tens of milliseconds while the make-up gain is applied.
        self._env_db: float | None = None
        self._pos = 0  # samples into the current 5 ms block
        self._sumsq = 0.0
        self._g_from = 1.0
        self._g_to = 1.0
        # Give back half of what the compressor takes from typical speech, so the voice keeps
        # most of its loudness; a loudness target, when set, evens out the rest after this.
        self._makeup = 1 / np.sqrt(self._gain(_SPEECH_DB))

    def _high_pass(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """One-pole high-pass, y[n] = a * (y[n-1] + x[n] - x[n-1]), solved a block at a time."""
        out = np.empty_like(x)
        a = self._a
        for start in range(0, x.size, _HP_BLOCK):
            xb = x[start : start + _HP_BLOCK]
            diff = np.diff(np.concatenate([[self._hp_x], xb]))
            powers = a ** np.arange(1, xb.size + 1)
            # y[n] = a^(n+1) * y[-1] + sum_k a^(n-k+1) * diff[k], as a scaled cumulative sum.
            yb = powers * (self._hp_y + np.cumsum(diff * a / powers))
            out[start : start + xb.size] = yb
            self._hp_x = float(xb[-1])
            self._hp_y = float(yb[-1])
        return out

    def _room(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Add the early reflections, reading back into the last chunk's tail."""
        joined = np.concatenate([self._history, x])
        out = x.copy()
        offset = self._history.size
        for delay, gain in zip(self._delays, self._gains, strict=True):
            out += gain * joined[offset - delay : offset - delay + x.size]
        self._history = joined[-self._history.size :]
        return out

    def _level(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Level the voice gently, on a fixed grid of 5 ms blocks whatever the chunking.

        Each block's samples ramp between the gains the two blocks before it settled on, so
        the gain never steps, needs no look-ahead, and does not depend on where a chunk
        boundary falls.
        """
        out = np.empty_like(x)
        at = 0
        while at < x.size:
            take = min(self._block - self._pos, x.size - at)
            segment = x[at : at + take]
            where = (self._pos + np.arange(take)) / self._block
            out[at : at + take] = segment * (self._g_from + (self._g_to - self._g_from) * where)
            self._sumsq += float(np.sum(segment**2))
            self._pos += take
            at += take
            if self._pos == self._block:
                self._close_block()
        return out * self._makeup

    def _gain(self, level_db: float) -> float:
        return 10 ** (float(_gain_db(np.array([level_db]), self._amount)[0]) / _DB)

    def _close_block(self) -> None:
        rms = np.sqrt(self._sumsq / self._block)
        level = _DB * np.log10(max(rms, 1e-3) / _FULL_SCALE)
        if self._env_db is None and level > _VOICED_DB:
            # The first voiced block: start the envelope at its level, not at silence, so the
            # gain reaches it over the next block instead of tens of milliseconds.
            self._env_db = level
        elif self._env_db is not None:
            coeff = self._attack if level > self._env_db else self._release
            self._env_db = coeff * self._env_db + (1 - coeff) * level
        self._g_from = self._g_to
        if self._env_db is not None:
            self._g_to = self._gain(self._env_db)
        self._pos = 0
        self._sumsq = 0.0

    def _apply(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._level(self._room(self._high_pass(x)))

    def process(self, pcm: bytes) -> bytes:
        """Return ``pcm`` with the call character, the same length.

        Parameters
        ----------
        pcm : bytes
            Mono 16-bit PCM, any length. A trailing odd byte is held for the next chunk.

        Returns
        -------
        bytes
            The processed PCM, clipped to full scale.
        """
        data = self._odd + pcm
        usable = len(data) // 2 * 2
        self._odd = data[usable:]
        samples = np.frombuffer(data[:usable], dtype=SAMPLE_DTYPE).astype(np.float64)
        if samples.size == 0:
            return b""
        return _to_pcm(self._apply(samples))

    def finish(self) -> bytes:
        """Return the reflections' tail after the last of the voice.

        Returns
        -------
        bytes
            A few milliseconds of PCM, as the room dies away.
        """
        self._odd = b""  # half a sample at the very end cannot be played
        tail = self._apply(np.zeros(self._history.size))
        return _to_pcm(tail) if np.any(np.abs(tail) >= 0.5) else b""


def _to_pcm(samples: NDArray[np.float64]) -> bytes:
    return np.clip(np.rint(samples), -32768, 32767).astype(SAMPLE_DTYPE).tobytes()
