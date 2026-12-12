"""Run the daemon: bind, publish the state file, serve until asked to stop, clean up."""

from __future__ import annotations

import logging
import os
import secrets
import signal
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Final

from fish_audio_suite_daemon.client import DaemonClient, DaemonError
from fish_audio_suite_daemon.config import DaemonConfig, state_dir, voice_config
from fish_audio_suite_daemon.engine_port import EnginePort
from fish_audio_suite_daemon.protocol import KEEPALIVE_S, PROTOCOL
from fish_audio_suite_daemon.server import DaemonHttpServer
from fish_audio_suite_daemon.service import DaemonService
from fish_audio_suite_daemon.state import (
    AlreadyRunningError,
    StateFile,
    publish_state,
    read_state,
    remove_state,
)
from fish_audio_suite_voice import VoiceEngine

__all__ = ["Daemon", "find_running", "serve"]

_log = logging.getLogger(__name__)
_IDLE_POLL_S: Final = 1.0
_SERVE_POLL_S: Final = 0.1


def find_running(directory: Path) -> StateFile | None:
    """Return the state of a daemon that answers ``/v1/status``.

    Parameters
    ----------
    directory : Path
        The state folder.

    Returns
    -------
    StateFile or None
        None when there is no state file or nothing answers, which is a stale file.
    """
    state = read_state(directory)
    return state if state is not None and _answers(state) else None


def _answers(state: StateFile) -> bool:
    # Probe the port whatever protocol the file names, so a file left by another version is
    # stale when nothing answers. A daemon that answers 401 is still a daemon.
    try:
        DaemonClient(state.port, state.token, timeout_s=2.0).status()
    except DaemonError as e:
        return e.code == "unauthorized"
    return True


class Daemon:
    """One daemon: a service, its HTTP server and its state file.

    Parameters
    ----------
    engine : EnginePort
        The voice engine, which the daemon closes when it is closed.
    config : DaemonConfig
        The daemon settings.
    directory : Path
        The state folder.
    keepalive_s : float, optional
        How often an idle event stream sends a comment.
    idle_poll_s : float, optional
        How often the idle exit is checked.
    poll_s : float, optional
        How often the server loop looks for a shutdown, which is how long one takes at most.

    Attributes
    ----------
    service : DaemonService
        The behaviour behind the routes.
    """

    def __init__(
        self,
        engine: EnginePort,
        config: DaemonConfig,
        directory: Path,
        *,
        keepalive_s: float = KEEPALIVE_S,
        idle_poll_s: float = _IDLE_POLL_S,
        poll_s: float = _SERVE_POLL_S,
    ) -> None:
        self._engine = engine
        self._directory = directory
        self._keepalive_s = keepalive_s
        self._idle_poll_s = idle_poll_s
        self._poll_s = poll_s
        self.service: DaemonService = DaemonService(engine, config)
        self._server: DaemonHttpServer | None = None
        self._state: StateFile | None = None

    @property
    def state(self) -> StateFile:
        """The state file's contents. Available after ``start``."""
        if self._state is None:
            raise RuntimeError("the daemon has not started")
        return self._state

    def start(self) -> StateFile:
        """Bind a loopback port and publish the state file.

        Returns
        -------
        StateFile
            What was written.

        Raises
        ------
        AlreadyRunningError
            If another daemon answers, or wins the race to write the state file.
        """
        existing = read_state(self._directory)
        if existing is not None:
            if _answers(existing):
                raise AlreadyRunningError("a voice daemon is already running")
            # Stale: nothing answers behind it. Remove only that file, never one a daemon
            # starting at the same moment has just published.
            remove_state(self._directory, pid=existing.pid, token=existing.token)
        token = secrets.token_urlsafe(32)
        server = DaemonHttpServer(self.service, token, keepalive_s=self._keepalive_s)
        state = StateFile(
            protocol=PROTOCOL,
            port=server.port,
            token=token,
            pid=os.getpid(),
            started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        try:
            publish_state(self._directory, state)
        except (AlreadyRunningError, OSError):
            server.server_close()
            raise
        self._server, self._state = server, state
        return state

    def serve_forever(self) -> None:
        """Serve until ``/v1/shutdown``, the idle exit or ``request_stop``, then clean up."""
        server = self._server
        if server is None:
            raise RuntimeError("start the daemon before serving")
        threading.Thread(
            target=self._watch, args=(server,), name="daemon-watch", daemon=True
        ).start()
        try:
            server.serve_forever(poll_interval=self._poll_s)
        finally:
            self.close()

    def request_stop(self) -> None:
        """Ask ``serve_forever`` to return. Safe from any thread or signal handler."""
        self.service.shutdown_requested.set()

    def _watch(self, server: DaemonHttpServer) -> None:
        requested = self.service.shutdown_requested
        while not requested.wait(self._idle_poll_s):
            if self.service.idle_expired():
                _log.info("idle for too long, exiting")
                break
        server.shutdown()

    def close(self) -> None:
        """Remove the state file, end the event streams and release the engine. Idempotent."""
        server, self._server = self._server, None
        if self._state is not None:
            remove_state(self._directory, pid=self._state.pid, token=self._state.token)
        self.service.close()
        self.service.hub.close()
        if server is not None:
            server.server_close()
        self._engine.close()


def serve(config: DaemonConfig, directory: Path | None = None) -> int:
    """Run a daemon in the foreground, with a real engine, until it is stopped.

    Parameters
    ----------
    config : DaemonConfig
        The daemon settings.
    directory : Path or None, optional
        The state folder. ``config.state_dir()`` when None.

    Returns
    -------
    int
        0 after a clean exit, 1 when another daemon is already running.
    """
    directory = directory or state_dir()
    daemon = Daemon(VoiceEngine(voice_config(config)), config, directory)
    try:
        state = daemon.start()
    except AlreadyRunningError:
        daemon.close()
        _log.error("a voice daemon is already running")
        return 1
    except BaseException:  # an OSError writing the state file: release the engine too
        daemon.close()
        raise

    def stop(_signum: int, _frame: FrameType | None) -> None:
        daemon.request_stop()

    for name in ("SIGINT", "SIGTERM"):
        signal.signal(getattr(signal, name), stop)
    _log.info("voice daemon %s listening on 127.0.0.1:%s", state.pid, state.port)
    daemon.serve_forever()
    return 0
