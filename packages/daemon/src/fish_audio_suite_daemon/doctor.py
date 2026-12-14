"""``fish-voice-daemon doctor``: local checks, each with a fix line. No network calls."""

from __future__ import annotations

import importlib
import shlex
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from fish_audio_suite_daemon import user_service
from fish_audio_suite_daemon.client import DaemonClient, DaemonError
from fish_audio_suite_daemon.config import (
    CONFIG_FILENAME,
    ENV_FILENAME,
    ConfigError,
    DaemonConfig,
    config_dir,
    env_file_path,
    env_file_problem,
    load_daemon_config,
    voice_config,
)
from fish_audio_suite_daemon.state import folder_problem

__all__ = ["Check", "run_checks"]

_BLUETOOTH_WORDS: Final = ("bluetooth", "airpods", "hands-free", "handsfree", "hfp", "bt ")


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
            "brew install portaudio; NixOS: set programs.nix-ld.enable = true, add portaudio to "
            "programs.nix-ld.libraries, install binutils, rebuild, log in again, and run through "
            "the plugin's fish-voice-daemon.sh or the dev shell) "
            "and the voice speakers extra",
        )
    return Check(name, ok=True, detail="importable")


def _device_name(device: Any) -> str:
    return str(device["name"]) if isinstance(device, dict) else str(device)  # pyright: ignore[reportUnknownArgumentType]


def _devices() -> list[Check]:
    """Name the default microphone and speaker, and warn about a Bluetooth headset.

    Nothing is reported when PortAudio is not importable (the PortAudio check says so), and no
    device is opened: this only lists them.
    """
    try:
        sd: Any = importlib.import_module("sounddevice")
        mic = sd.query_devices(kind="input")
        speaker = sd.query_devices(kind="output")
    except (ImportError, OSError, AttributeError):
        return []
    except ValueError as e:  # sounddevice: no device matching "input" or "output"
        return [
            Check(
                "audio devices",
                ok=False,
                detail=str(e),
                fix="connect a microphone and speaker, and pick them in the system sound settings",
            )
        ]
    except Exception as e:  # noqa: BLE001 - PortAudio's own error class, whatever it says
        return [
            Check("audio devices", ok=False, detail=str(e), fix="run the PortAudio check above")
        ]
    names = (_device_name(mic), _device_name(speaker))
    detail = f"in: {names[0]}; out: {names[1]}"
    # Only the microphone matters: a Bluetooth speaker stays at full quality until its mic opens.
    if any(w in names[0].lower() for w in _BLUETOOTH_WORDS):
        detail += (
            f". {names[0]} looks like a Bluetooth headset: its microphone switches it to phone-call"
            " quality, so speech sounds worse and listening may cut in late. A wired or built-in"
            " microphone is steadier"
        )
    return [Check("audio devices", ok=True, detail=detail)]


def _mic_permission() -> list[Check]:
    if sys.platform != "darwin":
        return []
    return [
        Check(
            "microphone permission",
            ok=True,
            detail="macOS asks once, for the app that starts the daemon (Terminal, iTerm, or the "
            "Claude app). If listening stays silent, allow it under System Settings > Privacy & "
            "Security > Microphone, then restart the daemon",
        )
    ]


def _uvx() -> Check:
    found = shutil.which("uvx")
    if found is not None:
        return Check("uvx (plugin hooks)", ok=True, detail=found)
    return Check(
        "uvx (plugin hooks)",
        ok=False,
        detail="uvx is not on PATH, so the plugin's hooks and MCP server cannot start the daemon",
        fix="install uv: curl -LsSf https://astral.sh/uv/install.sh | sh (or brew install uv)",
    )


def _service(env: Mapping[str, str] | None) -> Check:
    service = user_service.plan(env)
    name = "user service"
    if service.path is None:
        return Check(name, ok=True, detail="not supported on this platform yet")
    if service.path.exists():
        return Check(name, ok=True, detail=f"installed: {service.path}")
    return Check(
        name,
        ok=True,
        detail="not installed (optional: fish-voice-daemon service install starts the daemon at login)",
    )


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


def _env_file(config: DaemonConfig, env: Mapping[str, str] | None) -> Check:
    path = env_file_path(config, env)
    if path is None:
        return Check("env file", ok=True, detail=f"none ({ENV_FILENAME} is not present)")
    problem = env_file_problem(path)
    if problem is None:
        return Check("env file", ok=True, detail=f"{path} (user-only)")
    quoted = shlex.quote(str(path))
    if "can be read by other users" in problem:
        fix = f"chmod 600 {quoted}  (the daemon refuses to read it until then)"
    elif "owned by another user" in problem:
        fix = f"use a file you own: install -m 600 /dev/null {quoted}, then put your FISH_* values in it"
    else:
        fix = f"create it (mode 0600) or remove env_file from {CONFIG_FILENAME}"
    return Check("env file", ok=False, detail=problem, fix=fix)


def _keys(config: DaemonConfig, env: Mapping[str, str] | None, *, load_file: bool) -> list[Check]:
    unreadable: list[Check] = []
    try:
        loaded = voice_config(config, load_file=load_file, env=env)
    except ConfigError as e:  # the permissions were fine, but it is too big or not text
        fix = "keep it UTF-8 text, under 64 KiB"
        unreadable = [Check("env file (read)", ok=False, detail=str(e), fix=fix)]
        loaded = voice_config(config, load_file=False, env=env)
    key = loaded.fish_api_key.strip()
    voice = loaded.fish_voice_id.strip()
    return [
        *unreadable,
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
    env_check = _env_file(config, env)
    steps: list[Callable[[], list[Check]]] = [
        lambda: [_audio()],
        _devices,
        _mic_permission,
        lambda: [_uvx()],
        lambda: [config_check],
        lambda: [env_check],
        lambda: _keys(config, env, load_file=env_check.ok),
        lambda: [_folder(directory)],
        lambda: [_service(env)],
        lambda: [_daemon(directory)],
    ]
    return [check for step in steps for check in step()]
