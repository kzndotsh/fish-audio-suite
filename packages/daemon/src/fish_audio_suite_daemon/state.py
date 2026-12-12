"""The state file that tells a client where the daemon is and how to authenticate.

It lives in a folder only the user can open (mode 0700), and the file is mode 0600, because
its token is the daemon's only credential.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

__all__ = [
    "STATE_FILENAME",
    "AlreadyRunningError",
    "StateFile",
    "StateFolderError",
    "ensure_private_dir",
    "folder_problem",
    "publish_state",
    "read_state",
    "remove_state",
]

STATE_FILENAME: Final = "daemon.json"


class StateFolderError(OSError):
    """The state folder belongs to someone else, so its contents cannot be trusted."""


class AlreadyRunningError(RuntimeError):
    """A state file is already in place, so another daemon owns the folder."""


@dataclass(frozen=True, slots=True)
class StateFile:
    """What the daemon writes for its clients.

    Attributes
    ----------
    protocol : int
        The protocol version the daemon speaks.
    port : int
        The loopback port it listens on.
    token : str
        The bearer token every request needs.
    pid : int
        The daemon's process id.
    started_at : str
        When it started, ISO 8601 in UTC.
    """

    protocol: int
    port: int
    token: str
    pid: int
    started_at: str


def folder_problem(directory: Path) -> str | None:
    """Say what is wrong with a state folder's ownership or permissions.

    Parameters
    ----------
    directory : Path
        The folder to check.

    Returns
    -------
    str or None
        What is wrong, or None when it is fine or does not exist yet. Windows has no mode
        bits to check, so it passes.
    """
    try:
        info = directory.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode):
        return f"{directory} is a symbolic link"
    if not stat.S_ISDIR(info.st_mode):
        return f"{directory} is not a folder"
    if not hasattr(os, "getuid"):
        return None
    if info.st_uid != os.getuid():
        return f"{directory} is owned by another user"
    if stat.S_IMODE(info.st_mode) & 0o077:
        return f"{directory} is open to other users (mode {stat.S_IMODE(info.st_mode):04o})"
    return None


def ensure_private_dir(directory: Path) -> Path:
    """Create the state folder with mode 0700, or tighten one that exists.

    Parameters
    ----------
    directory : Path
        The folder.

    Returns
    -------
    Path
        The same folder.

    Raises
    ------
    StateFolderError
        If someone else owns it, or it is a symbolic link (which whoever can change it could
        point elsewhere).
    FileExistsError
        If it is a file.
    """
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise StateFolderError(f"{directory} is a symbolic link")
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise StateFolderError(f"{directory} is owned by another user")
    directory.chmod(0o700)
    return directory


def publish_state(directory: Path, state: StateFile) -> Path:
    """Write the state file, failing when one is already there.

    Parameters
    ----------
    directory : Path
        The state folder, made private if it is not.
    state : StateFile
        What to write.

    Returns
    -------
    Path
        The file.

    Raises
    ------
    AlreadyRunningError
        If a state file exists. Remove a stale one first (``remove_state``).

    Notes
    -----
    The file is written complete and linked into place, so a reader never sees half of it
    and two daemons starting together cannot both win.
    """
    ensure_private_dir(directory)
    final = directory / STATE_FILENAME
    temp = directory / f".{STATE_FILENAME}.{state.pid}.tmp"
    temp.unlink(missing_ok=True)  # left by a daemon that died with this pid
    # Exclusive and never through a link, so the token lands only in a file made here.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(temp, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(asdict(state), out)
        try:
            os.link(temp, final)
        except FileExistsError as e:
            raise AlreadyRunningError(f"{final} exists") from e
    finally:
        temp.unlink(missing_ok=True)
    return final


def read_state(directory: Path) -> StateFile | None:
    """Read the state file.

    Parameters
    ----------
    directory : Path
        The state folder.

    Returns
    -------
    StateFile or None
        None when the file is missing or is not a state file.
    """
    return _parse(directory / STATE_FILENAME)


def _parse(path: Path) -> StateFile | None:
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
        state = StateFile(
            protocol=int(raw["protocol"]),
            port=int(raw["port"]),
            token=str(raw["token"]),
            pid=int(raw["pid"]),
            started_at=str(raw["started_at"]),
        )
    # OverflowError: int() of an infinity, which json reads from 1e999.
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None
    # The token goes into a header: one with spaces or control characters cannot be ours.
    token = state.token
    if not token or not token.isascii() or not token.isprintable() or " " in token:
        return None
    return state


def remove_state(directory: Path, *, pid: int | None = None, token: str | None = None) -> None:
    """Delete the state file.

    Parameters
    ----------
    directory : Path
        The state folder.
    pid : int or None, optional
        Delete only when the file names this process id, so a daemon never removes the file
        of the one that replaced it. Delete whatever is there when None.
    token : str or None, optional
        Delete only when the file holds this token, which tells two files apart even when
        a process id was reused.

    Notes
    -----
    With a ``pid`` or ``token`` the file is first renamed aside, which is atomic, and only
    the file that was taken is checked. One that turns out to be another daemon's is put
    back, so a check and an unlink can never straddle a replacement.
    """
    final = directory / STATE_FILENAME
    if pid is None and token is None:
        with contextlib.suppress(OSError):
            final.unlink()
        return
    claim = directory / f".{STATE_FILENAME}.{os.getpid()}.{secrets.token_hex(4)}.remove"
    try:
        final.rename(claim)
    except OSError:
        return
    try:
        current = _parse(claim)
        if current is not None and pid in {None, current.pid} and token in {None, current.token}:
            return
        # Not the one we meant: put it back, unless a newer file has taken its place.
        with contextlib.suppress(OSError):
            os.link(claim, final)
    finally:
        claim.unlink(missing_ok=True)
