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

from fish_audio_suite_voice.capture.pcm import SAMPLE_DTYPE

__all__ = [
    "Duck",
]

_FULL: Final = 1.0
_DB_PER_AMPLITUDE_DECADE: Final = 20.0
_INT16_MIN: Final = -32768
_INT16_MAX: Final = 32767


class Duck:
    """A gain the playback sink applies to each slice, lowered and restored from any thread.

    Parameters
    ----------
    depth_db : float
        How far ``lower`` brings the volume down, in dB. 0 leaves it alone.

    Notes
    -----
    A change ramps across the next slice the sink plays (about 30 ms), so it never clicks.
    The sink applies it before the echo canceller's far-end tap, so the canceller is told
    what the speaker really played.
    """

    def __init__(self, depth_db: float) -> None:
        self._low = 10 ** (-depth_db / _DB_PER_AMPLITUDE_DECADE)
        self._lock = threading.Lock()
        self._target = _FULL
        self._gain = _FULL

    @property
    def lowered(self) -> bool:
        """Whether the volume is down, or on its way down."""
        with self._lock:
            return self._target < _FULL

    def lower(self) -> None:
        """Bring the volume down by the depth, from the next slice on."""
        with self._lock:
            self._target = self._low

    def restore(self) -> None:
        """Bring the volume back to full, from the next slice on."""
        with self._lock:
            self._target = _FULL

    def apply(self, pcm: bytes) -> bytes:
        """Return ``pcm`` at the current gain, ramped to the target across it.

        Parameters
        ----------
        pcm : bytes
            16-bit mono samples, a whole number of them.

        Returns
        -------
        bytes
            The same bytes when the gain is full and stays full.
        """
        with self._lock:
            start, end = self._gain, self._target
            self._gain = end
        if start == end == _FULL or not pcm:
            return pcm
        samples = np.frombuffer(pcm, dtype=SAMPLE_DTYPE).astype(np.float32)
        if start == end:
            samples *= end
        else:
            samples *= np.linspace(start, end, samples.size, dtype=np.float32)
        return np.clip(samples, _INT16_MIN, _INT16_MAX).astype(SAMPLE_DTYPE).tobytes()
