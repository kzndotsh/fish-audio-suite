"""The installed daemon version."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

__all__ = ["read_version"]

_DIST = "fish-audio-suite-daemon"
_UNKNOWN = "0+unknown"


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
