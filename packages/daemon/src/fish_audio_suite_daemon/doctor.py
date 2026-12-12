"""``fish-voice-daemon doctor``: local checks, each with a fix line. No network calls."""

from __future__ import annotations

import importlib
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from fish_audio_suite_daemon.client import DaemonClient, DaemonError
from fish_audio_suite_daemon.config import (
    CONFIG_FILENAME,
    ConfigError,
    DaemonConfig,
    config_dir,
    load_daemon_config,
    voice_config,
)
from fish_audio_suite_daemon.state import folder_problem

__all__ = ["Check", "run_checks"]


@dataclass(frozen=True, slots=True)
class Check:
    """One result of ``doctor``.

    Attributes
    ----------
    name : str
        What was checked.
    ok : bool
        Whether it passed.
    detail : str
        What was found.
    fix : str
        What to do about a failure. Empty when it passed.
    """

    name: str
    ok: bool
    detail: str
    fix: str = ""


def _audio() -> Check:
    name = "PortAudio (sounddevice)"
    try:
        importlib.import_module("sounddevice")
    except (ImportError, OSError) as e:
        return Check(
            name,
            ok=False,
            detail=str(e).splitlines()[0] if str(e) else type(e).__name__,
            fix="install PortAudio (Debian: sudo apt install libportaudio2; macOS: "
            "brew install portaudio) and the voice speakers extra",
        )
    return Check(name, ok=True, detail="importable")


def _config(env: Mapping[str, str] | None) -> tuple[Check, DaemonConfig]:
    path = config_dir(env) / CONFIG_FILENAME
    try:
        config = load_daemon_config(path, env)
    except ConfigError as e:
        return Check(
            "daemon.toml", ok=False, detail=str(e), fix=f"fix or delete {path}"
        ), DaemonConfig()
    found = "read" if path.exists() else "not present, defaults"
    return Check("daemon.toml", ok=True, detail=f"{path} ({found})"), config


def _keys(config: DaemonConfig) -> list[Check]:
    loaded = voice_config(config)
    key = loaded.fish_api_key.strip()
    voice = loaded.fish_voice_id.strip()
    return [
        Check(
            "FISH_API_KEY",
            ok=bool(key),
            detail="set" if key else "not set",
            fix="" if key else "export FISH_API_KEY=... in the environment that starts the daemon",
        ),
        Check(
            "voice id",
            ok=bool(voice),
            detail=voice or "not set",
            fix="" if voice else f"export FISH_VOICE_ID=... or set voice_id in {CONFIG_FILENAME}",
        ),
    ]


def _folder(directory: Path) -> Check:
    problem = folder_problem(directory)
    if problem is None:
        shown = "private" if directory.exists() else "will be created, mode 0700"
        return Check("state folder", ok=True, detail=f"{directory} ({shown})")
    if "open to other users" in problem:
        return Check(
            "state folder", ok=False, detail=problem, fix=f"chmod 700 {shlex.quote(str(directory))}"
        )
    fix = f"remove {directory} so the daemon can create it, or pass --state-dir"
    return Check("state folder", ok=False, detail=problem, fix=fix)


def _daemon(directory: Path) -> Check:
    try:
        status = DaemonClient.from_state(directory, timeout_s=2.0).status()
    except DaemonError as e:
        fix = "run: fish-voice-daemon start"
        if e.code == "protocol":  # start would find it running and leave it be
            fix = "stop it with the fish-voice-daemon that started it, then run this one's start"
        return Check("daemon", ok=False, detail=str(e), fix=fix)
    return Check("daemon", ok=True, detail=f"pid {status['pid']}, {status['state']}")


def run_checks(directory: Path, env: Mapping[str, str] | None = None) -> list[Check]:
    """Run every check.

    Parameters
    ----------
    directory : Path
        The state folder.
    env : Mapping or None, optional
        The environment that locates the config file. The process environment when None.

    Returns
    -------
    list of Check
        One per check, in the order they print.
    """
    config_check, config = _config(env)
    steps: list[Callable[[], list[Check]]] = [
        lambda: [_audio()],
        lambda: [config_check],
        lambda: _keys(config),
        lambda: [_folder(directory)],
        lambda: [_daemon(directory)],
    ]
    return [check for step in steps for check in step()]
