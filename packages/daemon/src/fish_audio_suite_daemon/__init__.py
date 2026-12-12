"""A per-user voice daemon: one mic and speaker, shared by many Claude Code sessions."""

from fish_audio_suite_daemon._version import read_version
from fish_audio_suite_daemon.client import DaemonClient, DaemonError
from fish_audio_suite_daemon.config import DaemonConfig, load_daemon_config
from fish_audio_suite_daemon.engine_port import EnginePort
from fish_audio_suite_daemon.protocol import PROTOCOL, DaemonState, ListenMode
from fish_audio_suite_daemon.runner import Daemon, find_running, serve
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
