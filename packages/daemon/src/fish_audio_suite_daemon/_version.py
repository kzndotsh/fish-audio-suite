"""The installed daemon version, and a fingerprint of the code it runs."""

from __future__ import annotations

import hashlib
import importlib.util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

__all__ = ["read_build", "read_version"]

_DIST = "fish-audio-suite-daemon"
_UNKNOWN = "0+unknown"
_PACKAGES = ("fish_audio_suite_daemon", "fish_audio_suite_voice", "fish_audio_suite_kit")
"""The import packages whose source makes up the daemon."""


def read_version() -> str:
    """Return the installed version of the daemon distribution.

    Returns
    -------
    str
        The version, or ``"0+unknown"`` when the package is not installed, as from a bare
        source checkout.
    """
    try:
        return version(_DIST)
    except PackageNotFoundError:
        return _UNKNOWN


def read_build() -> str:
    """Return the version plus a hash of the daemon's Python source as it is on disk now.

    A running daemon reads this once, as it starts, so it describes the code that process
    loaded. ``start`` compares it with a fresh read: a branch switch in a
    ``FISH_VOICE_SOURCE`` checkout, or a new release, changes the hash, and the daemon
    still running the old code is replaced.

    Returns
    -------
    str
        ``"<version>+<16 hex digits>"``. Packages that cannot be found hash as absent.
    """
    digest = hashlib.sha256()
    for name in _PACKAGES:
        spec = importlib.util.find_spec(name)  # finds the folder without importing it
        folders = list(spec.submodule_search_locations or []) if spec else []
        digest.update(f"{name}\0".encode())
        for folder in folders:
            root = Path(folder)
            for path in sorted(root.rglob("*.py")):
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(path.read_bytes())
    return f"{read_version()}+{digest.hexdigest()[:16]}"
