"""Run the daemon as a user service: a systemd user unit on Linux, a launchd agent on macOS.

``fish-voice-daemon service install`` writes the unit or plist and starts it, so the daemon is
up at login with the Fish key from an env file, whether or not a Claude Code session started
it. Nothing here touches the system outside the user's own folders, and the pieces that run
programs (``systemctl``, ``launchctl``) go through one function, so tests replace it.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from fish_audio_suite_daemon.config import ENV_FILENAME, config_dir, env_file_problem

__all__ = [
    "LAUNCHD_LABEL",
    "UNIT_NAME",
    "ServiceError",
    "ServicePlan",
    "ServiceStatus",
    "install",
    "plan",
    "render",
    "status",
    "uninstall",
]

UNIT_NAME: Final = "fish-voice-daemon.service"
"""The systemd user unit's file name."""
LAUNCHD_LABEL: Final = "sh.kzn.fish-voice-daemon"
"""The launchd agent's label, which also names its plist."""

type Kind = Literal["systemd", "launchd", "unsupported"]


class ServiceError(Exception):
    """The service could not be installed, removed or queried, and what to do about it."""


# Set by plugins/fish-voice/scripts/fish-voice-daemon.sh on NixOS; see ServicePlan.
_PORTAUDIO_DIR_ENV: Final = "_FISH_VOICE_PORTAUDIO_DIR"


@dataclass(frozen=True, slots=True)
class ServicePlan:
    """Where a service lives and what runs it.

    Attributes
    ----------
    kind : {"systemd", "launchd", "unsupported"}
        The service manager of this platform.
    path : Path or None
        The unit or plist file. None when the platform is unsupported.
    command : tuple of str
        The program and arguments the service runs: the current interpreter, the daemon's
        module, ``serve`` and ``--env-file``.
    library_path : str
        PortAudio's folder for ``LD_LIBRARY_PATH``, which the plugin's wrapper finds through
        nix-ld on NixOS and passes as ``_FISH_VOICE_PORTAUDIO_DIR``. Empty everywhere else.
    """

    kind: Kind
    path: Path | None
    command: tuple[str, ...]
    library_path: str = ""


@dataclass(frozen=True, slots=True)
class ServiceStatus:
    """What is installed.

    Attributes
    ----------
    installed : bool
        Whether the unit or plist file exists.
    detail : str
        One line for a person: the file, and whether the manager has it enabled or running.
    """

    installed: bool
    detail: str


def _run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - a fixed systemctl or launchctl command line
        list(command), capture_output=True, text=True, check=False, timeout=30
    )


def _kind(platform: str) -> Kind:
    if platform.startswith("linux"):
        return "systemd"
    if platform == "darwin":
        return "launchd"
    return "unsupported"


def plan(
    env: Mapping[str, str] | None = None,
    *,
    env_file: Path | None = None,
    state_dir: Path | None = None,
    platform: str | None = None,
) -> ServicePlan:
    """Work out where the service file goes and what it runs.

    Parameters
    ----------
    env : Mapping or None, optional
        The environment that locates the home and config folders. The process environment
        when None.
    env_file : Path or None, optional
        The env file the service passes as ``--env-file``. ``daemon.env`` in the config folder
        when None.
    state_dir : Path or None, optional
        A state folder to pass as ``--state-dir``. The daemon's per-user default when None.
    platform : str or None, optional
        ``sys.platform`` when None; tests pass their own.

    Returns
    -------
    ServicePlan
        The kind, the file and the command. The command runs this interpreter with
        ``-m fish_audio_suite_daemon``, so it works wherever it was installed (uvx, a venv).
    """
    env = os.environ if env is None else env
    kind = _kind(sys.platform if platform is None else platform)
    home = Path(env["HOME"]) if env.get("HOME") else Path.home()
    config = config_dir(env)
    command = [sys.executable, "-m", "fish_audio_suite_daemon"]
    if state_dir is not None:
        command += ["--state-dir", str(state_dir.expanduser().absolute())]
    command += [
        "serve",
        "--env-file",
        str((env_file or config / ENV_FILENAME).expanduser().absolute()),
    ]
    path: Path | None = None
    if kind == "systemd":
        path = config.parent / "systemd" / "user" / UNIT_NAME
    elif kind == "launchd":
        path = home / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    # The unit runs Python directly, not the wrapper, so it must carry the folder itself.
    return ServicePlan(kind, path, tuple(command), env.get(_PORTAUDIO_DIR_ENV, ""))


def _systemd_word(word: str) -> str:
    # systemd splits ExecStart on spaces and expands % and $, so quote and double them.
    escaped = word.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
    return f'"{escaped}"' if any(c in word for c in " \t'\"\\") else escaped


def render(service: ServicePlan, env: Mapping[str, str] | None = None) -> str:
    """Write the unit or plist text.

    Parameters
    ----------
    service : ServicePlan
        What ``plan`` returned.
    env : Mapping or None, optional
        The environment that locates the home folder, for the macOS log path.

    Returns
    -------
    str
        A systemd unit, or a launchd property list as XML.

    Raises
    ------
    ServiceError
        On a platform with no user service support, or when a path in the command has a line
        break or another control character, which would end the unit's line (and could add
        lines of its own) or is not allowed in a plist.
    """
    words = (*service.command, service.library_path)
    if any(ord(c) < 0x20 or c == "\x7f" for word in words for c in word):
        raise ServiceError(
            "a path in the service command has a line break or control character: "
            "move the interpreter or the env file to a plain path"
        )
    if service.kind == "systemd":
        exec_start = " ".join(_systemd_word(word) for word in service.command)
        library = (
            f"Environment={_systemd_word('LD_LIBRARY_PATH=' + service.library_path)}\n"
            if service.library_path
            else ""
        )
        return (
            "[Unit]\n"
            "Description=Fish Voice daemon: one microphone and speaker for Claude Code sessions\n"
            "StartLimitIntervalSec=60\n"
            "StartLimitBurst=5\n"
            "\n"
            "[Service]\n"
            "Type=simple\n"
            f"{library}"
            f"ExecStart={exec_start}\n"
            "Restart=on-failure\n"
            "RestartSec=3\n"
            "\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )
    if service.kind == "launchd":
        env = os.environ if env is None else env
        home = Path(env["HOME"]) if env.get("HOME") else Path.home()
        log = home / "Library" / "Logs" / "fish-voice-daemon.log"
        return plistlib.dumps(
            {
                "Label": LAUNCHD_LABEL,
                "ProgramArguments": list(service.command),
                "RunAtLoad": True,
                "KeepAlive": {"SuccessfulExit": False},
                "ProcessType": "Interactive",
                "StandardOutPath": str(log),
                "StandardErrorPath": str(log),
            }
        ).decode("utf-8")
    raise ServiceError("a user service is not supported on this platform yet")


def _failure(what: str, done: subprocess.CompletedProcess[str]) -> ServiceError:
    detail = (done.stderr or done.stdout).strip().splitlines()
    return ServiceError(
        f"{what} failed: {detail[-1] if detail else 'exit ' + str(done.returncode)}"
    )


def _check(command: Sequence[str], what: str) -> None:
    done = _run(command)
    if done.returncode != 0:
        raise _failure(what, done)


def _need_file(service: ServicePlan) -> Path:
    if service.path is None:
        raise ServiceError("a user service is not supported on this platform yet")
    return service.path


def install(service: ServicePlan, env: Mapping[str, str] | None = None) -> str:
    """Write the unit or plist, then enable and start it.

    Parameters
    ----------
    service : ServicePlan
        What ``plan`` returned.
    env : Mapping or None, optional
        The environment that locates the home folder.

    Returns
    -------
    str
        One line saying what was done.

    Raises
    ------
    ServiceError
        If the platform is unsupported, the env file the service names is missing or open to
        other users (the daemon would refuse it and the service would fail at once), or a
        ``systemctl`` or ``launchctl`` command fails.
    """
    path = _need_file(service)
    env_file = Path(service.command[service.command.index("--env-file") + 1])
    problem = env_file_problem(env_file)
    if problem is not None:
        raise ServiceError(
            f"{problem}. Write it (mode 0600) first: /fish-voice:setup does, or chmod 600 it"
        )
    text = render(service, env)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if service.kind == "systemd":
        _check(["systemctl", "--user", "daemon-reload"], "systemctl daemon-reload")
        _check(["systemctl", "--user", "enable", UNIT_NAME], "systemctl enable")
        # restart, not start: a reinstall must replace a running daemon's command and env.
        _check(["systemctl", "--user", "restart", UNIT_NAME], "systemctl restart")
        return f"installed and started {path}"
    target = f"gui/{os.getuid()}"
    _run(["launchctl", "bootout", f"{target}/{LAUNCHD_LABEL}"])  # a reinstall: ignore not loaded
    _check(["launchctl", "bootstrap", target, str(path)], "launchctl bootstrap")
    return f"installed and started {path}"


def uninstall(service: ServicePlan) -> str:
    """Stop and disable the service, and remove its file.

    Parameters
    ----------
    service : ServicePlan
        What ``plan`` returned.

    Returns
    -------
    str
        One line saying what was done.

    Raises
    ------
    ServiceError
        If the platform is unsupported, or the manager fails to stop the service (the file is
        then kept, so the service is not left running with nothing to remove it by), or
        ``systemctl`` fails to reload.
    """
    path = _need_file(service)
    if not path.exists():
        return "not installed"
    if service.kind == "systemd":
        _check(["systemctl", "--user", "disable", "--now", UNIT_NAME], "systemctl disable --now")
        path.unlink()
        _check(["systemctl", "--user", "daemon-reload"], "systemctl daemon-reload")
    else:
        agent = f"gui/{os.getuid()}/{LAUNCHD_LABEL}"
        stopped = _run(["launchctl", "bootout", agent])
        # A failed bootout is fine only when the agent was not loaded to begin with.
        if stopped.returncode != 0 and _run(["launchctl", "print", agent]).returncode == 0:
            raise _failure("launchctl bootout", stopped)
        path.unlink()
    return f"stopped and removed {path}"


def status(service: ServicePlan) -> ServiceStatus:
    """Say whether the service is installed and, if the manager answers, whether it runs.

    Parameters
    ----------
    service : ServicePlan
        What ``plan`` returned.

    Returns
    -------
    ServiceStatus
        Not installed when the file is missing. Otherwise the file and the manager's answers.
        A missing ``systemctl`` or ``launchctl`` is not an error: the file is still reported.
    """
    if service.path is None:
        return ServiceStatus(installed=False, detail="not supported on this platform yet")
    if not service.path.exists():
        return ServiceStatus(installed=False, detail="not installed")
    try:
        if service.kind == "systemd":
            enabled = _run(["systemctl", "--user", "is-enabled", UNIT_NAME]).stdout.strip()
            active = _run(["systemctl", "--user", "is-active", UNIT_NAME]).stdout.strip()
            state = f"{enabled or 'unknown'}, {active or 'unknown'}"
        else:
            loaded = _run(["launchctl", "print", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"])
            state = "loaded" if loaded.returncode == 0 else "not loaded"
    except (OSError, subprocess.TimeoutExpired):
        state = "manager did not answer"
    return ServiceStatus(installed=True, detail=f"{service.path} ({state})")
