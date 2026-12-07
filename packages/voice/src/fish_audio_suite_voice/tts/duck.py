"""Lower a reply's volume while speech over it is judged, and bring it back after.

When the barge-in gate trips with Fish as the judge, the reply goes on playing while Fish
decides whether the user said "mm-hmm" or is taking the turn, for up to
``BargeTune.judge_wait_s``. Played at full volume, the reply talks over the user for that
time. Ducking it lets the user hear they were noticed straight away; an acknowledgement
brings the volume back, and an interruption stops the reply as before.
"""

from __future__ import annotations

import threading
from typing import Final

import numpy as np

from fish_audio_suite_voice.capture.pcm import SAMPLE_BYTES, SAMPLE_DTYPE

__all__ = [
    "DUCK_ATTACK_S",
    "DUCK_RELEASE_S",
    "Duck",
]

# How long the volume takes to go all the way down, and all the way back up. Quick enough
# down that the user hears at once they were noticed, slower back up so an "mm-hmm" does
# not snap the reply back to full volume.
DUCK_ATTACK_S: Final = 0.15
DUCK_RELEASE_S: Final = 0.3
_FULL_DB: Final = 0.0
_DB_PER_AMPLITUDE_DECADE: Final = 20.0
_INT16_MIN: Final = -32768
_INT16_MAX: Final = 32767


def _amplitude(db: float | np.ndarray) -> np.ndarray:
    return np.power(10.0, np.asarray(db, dtype=np.float64) / _DB_PER_AMPLITUDE_DECADE)


class Duck:
    """A gain the playback sink applies to each slice, lowered and restored from any thread.

    Parameters
    ----------
    depth_db : float
        How far ``lower`` brings the volume down, in dB. 0 leaves it alone.

    Notes
    -----
    The gain moves in dB at a fixed rate, the whole depth in ``DUCK_ATTACK_S`` down and
    ``DUCK_RELEASE_S`` up, carried from one slice to the next. A ``lower`` or ``restore``
    partway through a fade turns it around from wherever the gain is, so it never jumps.
    The sink applies it before the echo canceller's far-end tap, so the canceller is told
    what the speaker really played.
    """

    def __init__(self, depth_db: float) -> None:
        self._depth_db = depth_db
        self._lock = threading.Lock()
        self._target_db = _FULL_DB
        self._db = _FULL_DB

    @property
    def lowered(self) -> bool:
        """Whether the volume is down, or on its way down."""
        with self._lock:
            return self._target_db < _FULL_DB

    def lower(self) -> None:
        """Fade the volume down by the depth, from the next slice on."""
        with self._lock:
            self._target_db = -self._depth_db

    def restore(self) -> None:
        """Fade the volume back to full, from the next slice on."""
        with self._lock:
            self._target_db = _FULL_DB

    def apply(self, pcm: bytes, sample_rate: int) -> bytes:
        """Return ``pcm`` at the current gain, moved toward the target across it.

        Parameters
        ----------
        pcm : bytes
            16-bit mono samples, a whole number of them.
        sample_rate : int
            Their rate, which sets how far the gain moves per sample.

        Returns
        -------
        bytes
            The same bytes when the gain is full and stays full.
        """
        count = len(pcm) // SAMPLE_BYTES
        with self._lock:
            start, target = self._db, self._target_db
            if count == 0 or start == target == _FULL_DB:
                return pcm
            if start == target:
                gain: float | np.ndarray = float(_amplitude(target))
            else:
                down = target < start
                seconds = DUCK_ATTACK_S if down else DUCK_RELEASE_S
                step = self._depth_db / (seconds * sample_rate)
                moved = np.arange(1, count + 1, dtype=np.float64) * step
                path = (
                    np.maximum(start - moved, target) if down else np.minimum(start + moved, target)
                )
                self._db = float(path[-1])
                gain = _amplitude(path)
        samples = np.frombuffer(pcm, dtype=SAMPLE_DTYPE).astype(np.float64) * gain
        return np.clip(np.rint(samples), _INT16_MIN, _INT16_MAX).astype(SAMPLE_DTYPE).tobytes()
