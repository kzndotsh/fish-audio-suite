"""The daemon's earcons: short tones, made here from sine waves, so no sound files ship.

They are played through the engine, never by a hook's own process, so the echo canceller knows
what the speaker made. Only the standard library is used.
"""

from __future__ import annotations

import math
import sys
from array import array
from typing import Final

__all__ = ["EARCONS", "SAMPLE_RATE", "render"]

SAMPLE_RATE: Final = 44_100
"""Samples per second of what ``render`` returns."""

_LEVEL: Final = 0.25
"""Peak amplitude, as a share of full scale: audible, never startling."""
_FADE_S: Final = 0.008
"""Fade in and out of each note, so it starts and ends without a click."""

_BIG_ENDIAN: Final = sys.byteorder == "big"

type Note = tuple[float, float]

EARCONS: Final[dict[str, tuple[Note, ...]]] = {
    "ready": ((660.0, 0.08), (880.0, 0.10)),
    "done": ((523.25, 0.07), (659.25, 0.07), (783.99, 0.12)),
    "attention": ((880.0, 0.08), (0.0, 0.05), (880.0, 0.08)),
    "error": ((330.0, 0.12), (220.0, 0.20)),
}
"""Each sound as its notes: a frequency in Hz (0 for a rest) and a length in seconds."""


def _note(frequency: float, seconds: float) -> array[int]:
    count = round(SAMPLE_RATE * seconds)
    fade = max(1, round(SAMPLE_RATE * _FADE_S))
    peak = _LEVEL * 32767
    samples = array("h")
    for i in range(count):
        if frequency <= 0:
            samples.append(0)
            continue
        envelope = min(1.0, i / fade, (count - 1 - i) / fade)
        samples.append(round(peak * envelope * math.sin(2 * math.pi * frequency * i / SAMPLE_RATE)))
    return samples


def render(name: str) -> bytes:
    """Make one earcon as PCM.

    Parameters
    ----------
    name : str
        A key of ``EARCONS``.

    Returns
    -------
    bytes
        Mono 16-bit little-endian PCM at ``SAMPLE_RATE``.

    Raises
    ------
    KeyError
        If ``name`` is not an earcon.
    """
    samples = array("h")
    for frequency, seconds in EARCONS[name]:
        samples.extend(_note(frequency, seconds))
    if _BIG_ENDIAN:  # pragma: no cover - no supported platform is big-endian
        samples.byteswap()
    return samples.tobytes()
