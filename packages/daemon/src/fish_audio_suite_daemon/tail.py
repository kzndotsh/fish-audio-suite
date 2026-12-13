"""``fish-voice-daemon tail``: print what the user says to a session, one line each.

The output is meant for a Claude Code plugin monitor: each line reaches Claude as a
notification, so a session where the hands-free mod does not run (WSL or SSH Desktop sessions,
where mods are off) still gets the user's words without a tool call.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from pathlib import Path
from typing import TextIO

from fish_audio_suite_daemon.client import DaemonClient, DaemonError

__all__ = ["follow", "line_for"]

_RETRY_FIRST_S = 1.0
_RETRY_MAX_S = 10.0
_QUICK_S = 2.0
"""The timeout of the status call that asks which sessions have a mod, in seconds."""


def line_for(text: str) -> str:
    """Format one utterance as the line ``tail`` prints.

    Parameters
    ----------
    text : str
        What was heard.

    Returns
    -------
    str
        ``heard: <text>`` on one line: any line break or run of spaces becomes one space.
    """
    return f"heard: {' '.join(text.split())}"


def _mod_attached(directory: Path, session: str | None) -> bool:
    """Say whether a hands-free mod is attached to ``session``. Unknown counts as not."""
    if session is None:
        return False
    try:
        status = DaemonClient.from_state(directory, timeout_s=_QUICK_S).status()
    except DaemonError:
        return False
    mods = status.get("mods")
    return isinstance(mods, list) and session in mods  # pyright: ignore[reportUnknownVariableType]


def _claim_if_free(directory: Path, session: str) -> None:
    """Take the floor for ``session`` when nobody holds it, so background words reach it.

    The armed listener addresses each utterance to the floor holder, and nothing claims the
    floor in a session that has made no voice call yet. A floor someone holds is left alone.
    """
    try:
        client = DaemonClient.from_state(directory, timeout_s=_QUICK_S)
        if client.status().get("floor") is None:
            client.claim_floor(session)
    except DaemonError:
        pass  # the stream's own retry covers a daemon that went away


def _silence_stdout() -> None:
    """Point stdout at the null device, so the exit's flush of a broken pipe stays quiet.

    Python flushes ``sys.stdout`` once more at exit; on a closed pipe that prints an ignored
    ``BrokenPipeError`` to stderr. This is the remedy the ``signal`` module's docs give.
    """
    with contextlib.suppress(OSError, ValueError):  # no real file descriptor behind it
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)


def follow(
    directory: Path,
    *,
    session: str | None = None,
    unless_mod: bool = False,
    out: TextIO | None = None,
    stop: threading.Event | None = None,
    retry_first_s: float = _RETRY_FIRST_S,
    retry_max_s: float = _RETRY_MAX_S,
) -> None:
    """Print each utterance addressed to a session, until stopped.

    Parameters
    ----------
    directory : Path
        The state folder.
    session : str or None, optional
        Only the utterances addressed to this session. Every session's when None. Each time
        it connects, it takes the floor for this session if nobody holds it, since the
        background listener addresses its utterances to the floor holder.
    unless_mod : bool, optional
        Stay silent for an utterance addressed to a session that has a hands-free mod
        attached (the daemon's ``mods`` list, from ``/v1/mod``), since the mod already sends
        those words as a prompt. Checked per utterance, so a mod attached later takes over.
    out : TextIO or None, optional
        Where lines go. ``sys.stdout`` when None.
    stop : threading.Event or None, optional
        Set to end the loop (checked as events arrive and between retries). Runs until
        interrupted when None.
    retry_first_s, retry_max_s : float, optional
        The wait before the first reconnect, which doubles up to the second.

    Notes
    -----
    It never fails and never prints anything but utterance lines: a daemon that is not
    running, restarts, or drops the stream is retried quietly. It returns when ``stop`` is
    set, or when ``out`` is closed (a ``BrokenPipeError``), which is how a monitor that went
    away ends it; when ``out`` is ``sys.stdout``, stdout is then pointed at the null device so
    the exit stays quiet.
    """
    out = sys.stdout if out is None else out
    stop = threading.Event() if stop is None else stop
    delay = retry_first_s
    while not stop.is_set():
        try:
            for event in DaemonClient.from_state(directory).events():
                delay = retry_first_s
                if stop.is_set():
                    return
                if event.get("type") == "hello" and session is not None:
                    _claim_if_free(directory, session)
                if event.get("type") != "utterance" or not event.get("text"):
                    continue
                target = event.get("session")
                if session is not None and target != session:
                    continue
                if unless_mod and _mod_attached(directory, target):
                    continue
                print(line_for(str(event["text"])), file=out, flush=True)
        except (DaemonError, OSError) as e:
            if isinstance(e, BrokenPipeError):
                if out is sys.stdout:
                    _silence_stdout()
                return
        if stop.wait(delay):
            return
        delay = min(delay * 2, retry_max_s)
