"""A per-user voice daemon: one mic and speaker, shared by many Claude Code sessions.

The names below load on first use, so a command that only talks to a running daemon (the
earcon a hook plays) does not import the voice engine and its audio libraries.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from fish_audio_suite_daemon._version import read_version
from fish_audio_suite_daemon.protocol import PROTOCOL, DaemonState, ListenMode

if TYPE_CHECKING:
    from fish_audio_suite_daemon.client import DaemonClient, DaemonError, find_running
    from fish_audio_suite_daemon.config import DaemonConfig, load_daemon_config
    from fish_audio_suite_daemon.engine_port import EnginePort
    from fish_audio_suite_daemon.runner import Daemon, serve
    from fish_audio_suite_daemon.state import StateFile

__version__ = read_version()

__all__ = [
    "PROTOCOL",
    "Daemon",
    "DaemonClient",
    "DaemonConfig",
    "DaemonError",
    "DaemonState",
    "EnginePort",
    "ListenMode",
    "StateFile",
    "__version__",
    "find_running",
    "load_daemon_config",
    "serve",
]

_LAZY = {
    "Daemon": "runner",
    "DaemonClient": "client",
    "DaemonConfig": "config",
    "DaemonError": "client",
    "EnginePort": "engine_port",
    "StateFile": "state",
    "find_running": "client",
    "load_daemon_config": "config",
    "serve": "runner",
}


def __getattr__(name: str) -> object:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
