"""Keep the daemon's log file from growing without limit.

The daemon's stdout and stderr go to a file (``daemon.log`` in the state folder, or the
launchd log on macOS). Native libraries write there too, beyond the reach of Python logging:
PortAudio's ALSA backend once wrote two lines per retry of a broken microphone, for days,
until the log was 5.2 GB in a tmpfs folder, so in RAM. ``watch_log_size`` empties the file
whenever it passes a cap. A log that is not a regular file, such as the journal's socket
under systemd, is left alone: the journal caps itself.
"""

from __future__ import annotations

import logging
import os
import stat
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Final

__all__ = ["LOG_CHECK_S", "LOG_MAX_BYTES", "cap_log", "rotate_old_log", "watch_log_size"]

LOG_MAX_BYTES: Final = 10 * 1024 * 1024
"""The size past which the daemon's log file is emptied, in bytes."""

LOG_CHECK_S: Final = 30.0
"""How often ``watch_log_size`` checks the log's size, in seconds."""

_STREAMS: Final = (1, 2)
_log = logging.getLogger(__name__)


def cap_log(max_bytes: int = LOG_MAX_BYTES, fds: Sequence[int] = _STREAMS) -> int:
    """Empty each log file behind ``fds`` that is bigger than ``max_bytes``.

    Parameters
    ----------
    max_bytes : int, optional
        The cap.
    fds : Sequence of int, optional
        The descriptors to check: stdout and stderr by default.

    Returns
    -------
    int
        The bytes freed, 0 when every file was under the cap.

    Notes
    -----
    The daemon's log is opened for appending, so after it is emptied every writer, the
    native ones included, carries on at its new end. An empty file keeps nothing of the
    flood, which is the point; the line logged after it says how big it was.
    """
    # Every descriptor on each file, so ``serve > log 2> log`` (two opens of one file) has
    # both switched to appending before the file is emptied.
    files: dict[tuple[int, int], tuple[int, list[int]]] = {}
    for fd in fds:
        try:
            info = os.fstat(fd)
        except OSError:  # closed
            continue
        if stat.S_ISREG(info.st_mode):
            key = (info.st_dev, info.st_ino)
            files.setdefault(key, (info.st_size, []))[1].append(fd)
    freed = 0
    for size, writers in files.values():
        if size <= max_bytes:
            continue
        try:
            for fd in writers:
                _append_from_now_on(fd)
            os.ftruncate(writers[0], 0)
        except OSError:  # read-only, or locked by another process on Windows
            continue
        freed += size
    if freed:
        _log.warning(
            "the log passed %d MB, so it was emptied (%d MB freed). A native library may be "
            "repeating an error: look at the lines that follow.",
            max_bytes // (1024 * 1024),
            freed // (1024 * 1024),
        )
    return freed


def _append_from_now_on(fd: int) -> None:
    """Turn on ``O_APPEND`` for ``fd``, so writes after a truncate land at the new end.

    ``start`` opens the log for appending already. A foreground ``serve > daemon.log`` does
    not, and without it the next write would go back to the old offset and leave the file as
    big as before, with a hole in front. Each write then appends atomically, native ones too.
    Windows has no ``fcntl``; there the log ``start`` opens is the one that matters.
    """
    try:
        import fcntl  # noqa: PLC0415 - POSIX only
    except ImportError:
        return
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    if not flags & os.O_APPEND:
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_APPEND)


def watch_log_size(
    stop: threading.Event,
    *,
    every_s: float = LOG_CHECK_S,
    max_bytes: int = LOG_MAX_BYTES,
    fds: Sequence[int] = _STREAMS,
) -> threading.Thread:
    """Start a thread that runs ``cap_log`` every ``every_s`` seconds until ``stop`` is set.

    Parameters
    ----------
    stop : threading.Event
        Ends the thread.
    every_s : float, optional
        Seconds between checks.
    max_bytes : int, optional
        The cap.
    fds : Sequence of int, optional
        The descriptors to check.

    Returns
    -------
    threading.Thread
        The started daemon thread.
    """

    def run() -> None:
        while not stop.wait(every_s):
            cap_log(max_bytes, fds)

    thread = threading.Thread(target=run, name="daemon-log-cap", daemon=True)
    thread.start()
    return thread


def rotate_old_log(log: Path, max_bytes: int = LOG_MAX_BYTES) -> bool:
    """Move a log left bigger than ``max_bytes`` by an earlier daemon to ``<log>.1``.

    Parameters
    ----------
    log : Path
        The log a new daemon is about to append to.
    max_bytes : int, optional
        The size past which it is moved aside.

    Returns
    -------
    bool
        Whether it was moved. A ``.1`` already there is replaced.
    """
    try:
        if log.stat().st_size <= max_bytes:
            return False
        log.replace(log.with_name(log.name + ".1"))
    except OSError:  # missing, or held open by a daemon on Windows
        return False
    return True
