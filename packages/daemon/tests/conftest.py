"""Fixtures: a daemon with a fake engine, on a real loopback socket."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from daemon_helpers import FakeEngine, Running

from fish_audio_suite_daemon import Daemon, DaemonClient, DaemonConfig


@pytest.fixture(autouse=True)
def _no_user_config(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the user's own daemon.toml and daemon.env out of every test."""
    folder = tmp_path_factory.mktemp("config")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(folder))
    monkeypatch.setenv("APPDATA", str(folder))


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def make_daemon(
    tmp_path: Path, socket_enabled: None, engine: FakeEngine
) -> Iterator[Callable[..., Running]]:
    """Start daemons on port 0 and stop them, and check each cleaned its state file up."""
    started: list[Running] = []

    def make(config: DaemonConfig | None = None, **kwargs: float) -> Running:
        kwargs.setdefault("poll_s", 0.01)
        directory = tmp_path / "state"
        daemon = Daemon(
            engine,
            config or DaemonConfig(),
            directory,
            keepalive_s=kwargs.pop("keepalive_s", 0.05),
            **kwargs,
        )
        state = daemon.start()
        thread = threading.Thread(target=daemon.serve_forever, daemon=True)
        thread.start()
        running = Running(
            daemon, engine, DaemonClient.from_file(state, timeout_s=5), directory, thread
        )
        started.append(running)
        return running

    yield make
    for running in started:
        running.daemon.request_stop()
        running.thread.join(timeout=5)
        assert not running.thread.is_alive()
        assert not (running.directory / "daemon.json").exists()


@pytest.fixture
def running(make_daemon: Callable[..., Running]) -> Running:
    return make_daemon()
