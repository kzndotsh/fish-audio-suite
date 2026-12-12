"""The daemon's settings: a small TOML file, and the voice settings it hands to the engine.

The file is ``daemon.toml`` in the user config folder (``$XDG_CONFIG_HOME/fish-voice``,
``~/.config/fish-voice``, or ``%APPDATA%/fish-voice`` on Windows). The Fish key, base and the
audio and speech tunes come from the process environment through the voice package's
``load_config``, so the daemon reads them exactly as ``fish-voice`` does.
"""

from __future__ import annotations

import math
import os
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

from fish_audio_suite_daemon.protocol import LISTEN_MODES, ListenMode

if TYPE_CHECKING:  # the voice package is heavy to import: only the daemon itself needs it
    from fish_audio_suite_voice.config.settings import VoiceCliConfig

__all__ = [
    "CONFIG_FILENAME",
    "ConfigError",
    "DaemonConfig",
    "config_dir",
    "load_daemon_config",
    "state_dir",
    "voice_config",
]

CONFIG_FILENAME: Final = "daemon.toml"
_APP_DIR: Final = "fish-voice"
_KEYS: Final = frozenset({"listen_mode", "voice_id", "idle_exit_s"})


class ConfigError(ValueError):
    """The config file cannot be read or holds a value the daemon does not accept."""


@dataclass(frozen=True, slots=True)
class DaemonConfig:
    """The daemon's own settings.

    Attributes
    ----------
    listen_mode : {"toggle", "always-on"}
        What ``arm`` does: one listen per call, or a loop until ``disarm``.
    voice_id : str or None
        The Fish voice to speak in when ``FISH_VOICE_ID`` is not set. None means none.
    idle_exit_s : float
        Exit after this many seconds with no request, no event client and nothing armed.
        0 never exits.
    """

    listen_mode: ListenMode = "toggle"
    voice_id: str | None = None
    idle_exit_s: float = 0.0


def _home(env: Mapping[str, str]) -> Path:
    return Path(env["HOME"]) if env.get("HOME") else Path.home()


def _absolute(env: Mapping[str, str], name: str) -> Path | None:
    # The XDG spec says a relative path in these variables is invalid and ignored.
    value = env.get(name, "")
    return Path(value) if value and Path(value).is_absolute() else None


def config_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the folder that holds ``daemon.toml``.

    Parameters
    ----------
    env : Mapping or None, optional
        The environment to read. The process environment when None.

    Returns
    -------
    Path
        ``$XDG_CONFIG_HOME/fish-voice``, else ``~/.config/fish-voice``; on Windows
        ``%APPDATA%/fish-voice``.
    """
    env = os.environ if env is None else env
    if sys.platform == "win32" and env.get("APPDATA"):
        return Path(env["APPDATA"]) / _APP_DIR
    base = _absolute(env, "XDG_CONFIG_HOME") or _home(env) / ".config"
    return base / _APP_DIR


def state_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the user-only folder that holds the state file and the log.

    Parameters
    ----------
    env : Mapping or None, optional
        The environment to read. The process environment when None.

    Returns
    -------
    Path
        ``$XDG_RUNTIME_DIR/fish-voice`` when that is set, else ``$XDG_STATE_HOME/fish-voice``,
        else ``~/.local/state/fish-voice``; on Windows ``%LOCALAPPDATA%/fish-voice``.
    """
    env = os.environ if env is None else env
    runtime = _absolute(env, "XDG_RUNTIME_DIR")
    if runtime is not None:
        return runtime / _APP_DIR
    if sys.platform == "win32" and env.get("LOCALAPPDATA"):
        return Path(env["LOCALAPPDATA"]) / _APP_DIR
    base = _absolute(env, "XDG_STATE_HOME") or _home(env) / ".local" / "state"
    return base / _APP_DIR


def load_daemon_config(
    path: Path | None = None, env: Mapping[str, str] | None = None
) -> DaemonConfig:
    """Read ``daemon.toml``.

    Parameters
    ----------
    path : Path or None, optional
        The file. ``daemon.toml`` in ``config_dir(env)`` when None.
    env : Mapping or None, optional
        The environment that locates the default file.

    Returns
    -------
    DaemonConfig
        The settings. The defaults when the file is missing.

    Raises
    ------
    ConfigError
        If the file is not valid TOML, names a setting the daemon does not have, or holds a
        value out of range.
    """
    path = path or config_dir(env) / CONFIG_FILENAME
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return DaemonConfig()
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    unknown = sorted(set(raw) - _KEYS)
    if unknown:
        raise ConfigError(f"{path}: unknown setting {', '.join(unknown)}; use {sorted(_KEYS)}")
    mode = raw.get("listen_mode", "toggle")
    if mode not in LISTEN_MODES:
        raise ConfigError(f"{path}: listen_mode must be one of {', '.join(LISTEN_MODES)}")
    voice = raw.get("voice_id")
    if voice is not None and not isinstance(voice, str):
        raise ConfigError(f"{path}: voice_id must be a string")
    idle = raw.get("idle_exit_s", 0)
    if (
        isinstance(idle, bool)
        or not isinstance(idle, int | float)
        or not math.isfinite(idle)
        or idle < 0
    ):
        raise ConfigError(f"{path}: idle_exit_s must be a number of seconds, 0 or more")
    return DaemonConfig(listen_mode=mode, voice_id=(voice or "").strip() or None, idle_exit_s=idle)


def voice_config(config: DaemonConfig) -> VoiceCliConfig:
    """Build the engine's settings.

    Parameters
    ----------
    config : DaemonConfig
        The daemon settings.

    Returns
    -------
    VoiceCliConfig
        The voice package's settings from the environment. ``voice_id`` from the config file
        fills in only when ``FISH_VOICE_ID`` is blank.
    """
    from fish_audio_suite_voice.config.settings import load_config  # noqa: PLC0415 - heavy

    loaded = load_config()
    if config.voice_id and not loaded.fish_voice_id.strip():
        return replace(loaded, fish_voice_id=config.voice_id)
    return loaded
