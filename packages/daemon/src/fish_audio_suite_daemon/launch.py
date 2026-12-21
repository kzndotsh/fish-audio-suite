"""Start the daemon in the background, for the ``start`` command and the MCP server."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Final

from fish_audio_suite_daemon._version import read_build
from fish_audio_suite_daemon.client import DaemonClient, DaemonError, find_running
from fish_audio_suite_daemon.log_cap import rotate_old_log
from fish_audio_suite_daemon.protocol import PROTOCOL, ListenMode
from fish_audio_suite_daemon.state import StateFile, ensure_private_dir, read_state

__all__ = ["start_background"]

START_WAIT_S: Final = 20.0
"""How long ``start_background`` waits for the new daemon to answer, in seconds."""

REPLACE_WAIT_S: Final = 10.0
"""How long ``start_background`` waits for a daemon running old code to exit, in seconds."""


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
        The state folder. Its ``daemon.log`` takes the new daemon's output. One left bigger
        than ``log_cap.LOG_MAX_BYTES`` by an earlier daemon is moved to ``daemon.log.1`` first.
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
        The running daemon's state, and whether this call started it. A daemon that runs other
        code than this process (its ``build`` differs, as after a branch switch in a
        ``FISH_VOICE_SOURCE`` checkout or a plugin update) is shut down and replaced. The child inherits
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
        if not _runs_other_code(running):
            return running, False
        _shut_down(directory, running)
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
    # A log an earlier daemon left oversized moves to daemon.log.1, so the new one starts small.
    rotate_old_log(log)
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


def _runs_other_code(state: StateFile) -> bool:
    """Say whether the daemon's ``build`` differs from the code on disk now.

    A daemon that speaks another protocol, or is too old to report a build, runs other code
    too. One that does not answer the status call (another token, say) is left alone.
    """
    try:  # first, so a port that now belongs to another daemon is left alone
        status = DaemonClient(state.port, state.token, timeout_s=2.0).status()
    except DaemonError:
        return False
    return state.protocol != PROTOCOL or status.get("build") != read_build()


def _shut_down(directory: Path, state: StateFile) -> None:
    """Ask the daemon to shut down and wait until its state file is gone.

    Raises
    ------
    DaemonError
        With code ``start_failed`` when it is still running after ``REPLACE_WAIT_S``.
    """
    try:
        # Not from_file: that refuses a daemon on another protocol, which is one to replace.
        DaemonClient(state.port, state.token, timeout_s=2.0).shutdown()
    except DaemonError as e:
        if e.code != "unreachable":  # unreachable: it already went
            raise
    deadline = time.monotonic() + REPLACE_WAIT_S
    while time.monotonic() < deadline:
        current = read_state(directory)
        if current is None or current.token != state.token:
            return
        time.sleep(0.05)
    raise DaemonError(
        f"the daemon (pid {state.pid}) runs old code and did not stop", code="start_failed"
    )
