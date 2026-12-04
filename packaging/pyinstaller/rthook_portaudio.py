"""Point sounddevice at the PortAudio bundled with the Linux binary.

On Linux, sounddevice finds PortAudio only through ``ctypes.util.find_library``, which
searches the system, not the bundle. This runs before the app and answers ``portaudio``
with the bundled copy, so the binary works on a machine without PortAudio installed.
"""

import ctypes.util
import os
import sys

_BUNDLED = os.path.join(getattr(sys, "_MEIPASS", ""), "libportaudio.so.2")
_find_library = ctypes.util.find_library


def _find_bundled_first(name: str) -> str | None:
    if name == "portaudio" and os.path.exists(_BUNDLED):
        return _BUNDLED
    return _find_library(name)


ctypes.util.find_library = _find_bundled_first
