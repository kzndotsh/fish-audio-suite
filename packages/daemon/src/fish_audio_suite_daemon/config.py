"""The daemon's settings: a small TOML file, and the voice settings it hands to the engine.

The file is ``daemon.toml`` in the user config folder (``$XDG_CONFIG_HOME/fish-voice``,
``~/.config/fish-voice``, or ``%APPDATA%/fish-voice`` on Windows). The Fish key, base and the
audio and speech tunes come from the process environment through the voice package's
``load_config``, so the daemon reads them exactly as ``fish-voice`` does. An optional user-only
env file (``env_file`` in ``daemon.toml``, ``--env-file``, or ``daemon.env`` beside it) supplies
the ``FISH_*`` values to a daemon that no Claude Code session started.
"""

from __future__ import annotations

import math
import os
import stat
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
    "ENV_FILENAME",
    "ConfigError",
    "DaemonConfig",
    "config_dir",
    "env_file_path",
    "env_file_problem",
    "load_daemon_config",
    "load_env_file",
    "state_dir",
    "voice_config",
]

CONFIG_FILENAME: Final = "daemon.toml"
ENV_FILENAME: Final = "daemon.env"
"""The env file the daemon reads from the config folder when ``env_file`` names none."""
ENV_PREFIX: Final = "FISH_"
_MAX_ENV_BYTES: Final = 64 * 1024
_APP_DIR: Final = "fish-voice"
DAEMON_VAD: Final = 2
"""``FISH_VOICE_VAD`` unless set: the pickier detector, since a terminal user types all the time."""
DAEMON_BARGE_RMS: Final = 800.0
"""``FISH_VOICE_BARGE_RMS`` unless set: above most key clicks with the mic gain on (issue #58)."""
_KEYS: Final = frozenset({"listen_mode", "voice_id", "idle_exit_s", "env_file"})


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
    env_file : Path or None
        A user-only dotenv file whose ``FISH_*`` values the daemon loads before it builds the
        engine, never replacing a variable already set. None means ``daemon.env`` in the config
        folder when that exists. A path in ``daemon.toml`` may start with ``~`` and, when
        relative, is relative to the config folder.
    """

    listen_mode: ListenMode = "toggle"
    voice_id: str | None = None
    idle_exit_s: float = 0.0
    env_file: Path | None = None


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
    env_file = raw.get("env_file")
    if env_file is not None and (not isinstance(env_file, str) or not env_file.strip()):
        raise ConfigError(f"{path}: env_file must be a path")
    return DaemonConfig(
        listen_mode=mode,
        voice_id=(voice or "").strip() or None,
        idle_exit_s=idle,
        env_file=None if env_file is None else _config_relative(path, env_file.strip(), env),
    )


def _config_relative(config_file: Path, value: str, env: Mapping[str, str] | None) -> Path:
    home = _home(os.environ if env is None else env)
    target = Path(home / value[2:]) if value.startswith("~/") else Path(value)
    return target if target.is_absolute() else config_file.parent / target


def env_file_path(config: DaemonConfig, env: Mapping[str, str] | None = None) -> Path | None:
    """Return the env file the daemon will read, if any.

    Parameters
    ----------
    config : DaemonConfig
        The daemon settings.
    env : Mapping or None, optional
        The environment that locates the config folder.

    Returns
    -------
    Path or None
        ``config.env_file``, else ``daemon.env`` in the config folder when it exists, else None.
    """
    if config.env_file is not None:
        return config.env_file
    default = config_dir(env) / ENV_FILENAME
    return default if default.exists() else None


def env_file_problem(path: Path) -> str | None:
    """Say why an env file may not be read: it is missing, or other users can read it.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    str or None
        What is wrong, or None when it is a regular file only its owner can open. Windows has
        no mode bits to check, so only its existence is.
    """
    try:
        info = path.stat()
    except OSError as e:
        return f"cannot read {path}: {e.strerror or type(e).__name__}"
    return _stat_problem(path, info)


def _stat_problem(path: Path, info: os.stat_result) -> str | None:
    if not stat.S_ISREG(info.st_mode):
        return f"{path} is not a file"
    if not hasattr(os, "getuid"):
        return None
    if info.st_uid != os.getuid():
        return f"{path} is owned by another user"
    if stat.S_IMODE(info.st_mode) & 0o077:
        return f"{path} can be read by other users (mode {stat.S_IMODE(info.st_mode):04o})"
    return None


def _read_private(path: Path) -> str:
    """Open ``path`` once, check the open file's owner and mode, and return its text.

    The checks run on the file descriptor (``fstat``), not on the name, so a file swapped in
    after a check by name (a symlink, a rename) is never read. ``O_NONBLOCK`` keeps a FIFO put
    in its place from blocking the open; it is refused as not a file.
    """
    flags = os.O_RDONLY
    for name in ("O_NONBLOCK", "O_CLOEXEC", "O_BINARY"):
        flags |= getattr(os, name, 0)
    try:
        fd = os.open(path, flags)
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror or type(e).__name__}") from e
    with os.fdopen(fd, "rb") as file:
        problem = _stat_problem(path, os.fstat(file.fileno()))
        if problem is not None:
            raise ConfigError(problem)
        data = file.read(_MAX_ENV_BYTES + 1)
    if len(data) > _MAX_ENV_BYTES:
        raise ConfigError(f"{path} is larger than {_MAX_ENV_BYTES // 1024} KiB")
    try:
        return data.decode("utf-8-sig")  # utf-8-sig drops a leading BOM
    except UnicodeDecodeError as e:
        raise ConfigError(f"cannot read {path} as text") from e


def load_env_file(config: DaemonConfig, env: Mapping[str, str] | None = None) -> Path | None:
    """Load the ``FISH_*`` values of the env file into the process environment.

    Parameters
    ----------
    config : DaemonConfig
        The daemon settings.
    env : Mapping or None, optional
        The environment that locates the default file.

    Returns
    -------
    Path or None
        The file that was read, or None when there is none to read.

    Raises
    ------
    ConfigError
        If the file is missing, is not a file only its owner can open, is over 64 KiB, or is
        not text.

    Notes
    -----
    It parses the file as the voice package's ``load_dotenv`` does, so a variable already set
    always wins, and takes only keys that start with ``FISH_``. The file is opened once and
    its owner and mode are checked on the open file, so it cannot be swapped between the
    check and the read.
    """
    path = env_file_path(config, env)
    if path is None:
        return None
    text = _read_private(path)
    from fish_audio_suite_voice.config.dotenv import apply_dotenv_text  # noqa: PLC0415 - heavy

    apply_dotenv_text(text, source=path, prefix=ENV_PREFIX)
    return path


def voice_config(
    config: DaemonConfig, *, load_file: bool = True, env: Mapping[str, str] | None = None
) -> VoiceCliConfig:
    """Build the engine's settings.

    Parameters
    ----------
    config : DaemonConfig
        The daemon settings.
    load_file : bool, optional
        Load the env file first (see ``load_env_file``). ``doctor`` turns it off for a file
        it has reported as unsafe.
    env : Mapping or None, optional
        The environment that locates the default env file, as for ``load_env_file``.

    Returns
    -------
    VoiceCliConfig
        The voice package's settings from the environment. ``voice_id`` from the config file
        fills in only when ``FISH_VOICE_ID`` is blank. Unless the environment or the env file
        sets them, ``FISH_VOICE_VAD`` is ``DAEMON_VAD`` and ``FISH_VOICE_BARGE_RMS`` is
        ``DAEMON_BARGE_RMS``: harder to trip than ``fish-voice``'s defaults, because the
        daemon speaks while its user types, and it has no Fish judge to catch a key click.

    Raises
    ------
    ConfigError
        If the env file cannot be used.
    """
    from fish_audio_suite_voice.config.settings import load_config  # noqa: PLC0415 - heavy

    if load_file:
        load_env_file(config, env)
    loaded = load_config()
    if not os.environ.get("FISH_VOICE_VAD", "").strip():  # blank counts as unset, as in voice
        loaded = replace(loaded, listen=replace(loaded.listen, vad_aggressiveness=DAEMON_VAD))
    if not os.environ.get("FISH_VOICE_BARGE_RMS", "").strip():  # blank counts as unset, as in voice
        loaded = replace(loaded, barge=replace(loaded.barge, min_rms=DAEMON_BARGE_RMS))
    if config.voice_id and not loaded.fish_voice_id.strip():
        return replace(loaded, fish_voice_id=config.voice_id)
    return loaded
