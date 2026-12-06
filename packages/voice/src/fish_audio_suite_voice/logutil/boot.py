"""How long start-up takes, phase by phase: ``boot.<phase>`` lines until the first listen.

Each phase is logged once, with the time since the app's modules were first loaded and
since the phase before it, as the Animates client's ``BootTrace`` does. A slow start then
shows which step was slow: loading, the HTTP client, the session, or the first listen.
"""

from __future__ import annotations

import threading
import time
from typing import Final

from fish_audio_suite_voice.logutil.debug import debug

__all__ = [
    "boot_phase",
]

# The first import of the logging package is among the first things the CLI does.
_STARTED: Final = time.perf_counter()


class _Boot:
    def __init__(self) -> None:
        self.last = _STARTED
        self.seen: set[str] = set()
        self.lock = threading.Lock()


_BOOT: Final = _Boot()


def boot_phase(name: str) -> None:
    """Log that start-up reached ``name``, once per name.

    Parameters
    ----------
    name : str
        The phase, such as ``logging`` or ``ready``.
    """
    with _BOOT.lock:
        if name in _BOOT.seen:
            return
        _BOOT.seen.add(name)
        now = time.perf_counter()
        step_ms, _BOOT.last = (now - _BOOT.last) * 1000, now
    debug("boot.{} since_start={:.0f}ms step={:.0f}ms", name, (now - _STARTED) * 1000, step_ms)
