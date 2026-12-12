"""Start the daemon in the background, for the ``start`` command and the MCP server."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Final

from fish_audio_suite_daemon.client import DaemonError, find_running
from fish_audio_suite_daemon.protocol import ListenMode
from fish_audio_suite_daemon.state import StateFile, ensure_private_dir

__all__ = ["start_background"]

START_WAIT_S: Final = 20.0
"""How long ``start_background`` waits for the new daemon to answer, in seconds."""


def start_background(
    directory: Path,
    *,
    listen_mode: ListenMode | None = None,
    idle_exit_s: float | None = None,
    env_file: Path | None = None,
    wait_s: float | None = None,
) -> tuple[StateFile, bool]:
    """Spawn a detached ``serve`` and wait until it answers, unless one already does.

    Parameters
    ----------
    directory : Path
        The state folder. Its ``daemon.log`` takes the new daemon's output.
    listen_mode : {"toggle", "always-on"} or None, optional
        Overrides ``daemon.toml``.
    idle_exit_s : float or None, optional
        Overrides ``idle_exit_s`` in ``daemon.toml``.
    env_file : Path or None, optional
        Overrides ``env_file`` in ``daemon.toml``: a user-only dotenv file the daemon loads its
        ``FISH_*`` values from. Pass an absolute path.
    wait_s : float or None, optional
        How long to wait for the daemon to answer. ``START_WAIT_S`` when None.

    Returns
    -------
    tuple of (StateFile, bool)
        The running daemon's state, and whether this call started it. The child inherits
        this process's environment, which is where the Fish key and voice come from.

    Raises
    ------
    DaemonError
        With code ``start_failed`` when the daemon exited or did not answer in time.
    StateFolderError
        If the state folder belongs to another user or is a link.
    OSError
        If the log cannot be written or the process cannot be spawned.
    """
    # First, so a folder someone else owns or links is refused before its file is trusted.
    ensure_private_dir(directory)
    running = find_running(directory)
    if running is not None:
        return running, False
    log = directory / "daemon.log"
    command = [sys.executable, "-m", "fish_audio_suite_daemon", "--state-dir", str(directory)]
    command.append("serve")
    if listen_mode is not None:
        command += ["--listen-mode", listen_mode]
    if idle_exit_s is not None:
        command += ["--idle-exit", str(idle_exit_s)]
    if env_file is not None:
        command += ["--env-file", str(env_file)]
    detach: dict[str, object] = {"start_new_session": True}
    if sys.platform == "win32":
        detach = {"creationflags": getattr(subprocess, "DETACHED_PROCESS", 0) | 0x200}
    log.touch(mode=0o600)
    with log.open("ab") as out:
        proc = subprocess.Popen(  # noqa: S603 - our own interpreter and module
            command,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            **detach,  # pyright: ignore[reportCallIssue,reportArgumentType]
        )
    deadline = time.monotonic() + (START_WAIT_S if wait_s is None else wait_s)
    while time.monotonic() < deadline:
        state = find_running(directory)
        if state is not None:
            # Another start may have won the race: then this child exits and is not the one.
            return state, state.pid == proc.pid
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    raise DaemonError(f"the daemon did not start; see {log}", code="start_failed")
