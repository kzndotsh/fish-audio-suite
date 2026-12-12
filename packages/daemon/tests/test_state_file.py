"""The state file: permissions, contents, cleanup and the one-daemon rule."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from daemon_helpers import FakeEngine, Running

from fish_audio_suite_daemon import Daemon, DaemonConfig, StateFile, find_running
from fish_audio_suite_daemon.state import (
    STATE_FILENAME,
    AlreadyRunningError,
    StateFolderError,
    ensure_private_dir,
    folder_problem,
    publish_state,
    read_state,
    remove_state,
)

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")


def _state(pid: int = 1234) -> StateFile:
    return StateFile(
        protocol=1, port=4242, token="tok", pid=pid, started_at="2026-01-01T00:00:00+00:00"
    )


@posix_only
def test_the_folder_is_0700_and_the_file_0600(running: Running) -> None:
    assert stat.S_IMODE(running.directory.stat().st_mode) == 0o700
    assert stat.S_IMODE((running.directory / STATE_FILENAME).stat().st_mode) == 0o600


def test_the_file_holds_the_protocol_port_token_pid_and_start_time(running: Running) -> None:
    raw = json.loads((running.directory / STATE_FILENAME).read_text())
    assert set(raw) == {"protocol", "port", "token", "pid", "started_at"}
    assert raw["protocol"] == 1
    assert raw["port"] == running.port
    assert raw["pid"] == os.getpid()
    assert len(raw["token"]) >= 32
    assert raw["started_at"].endswith("+00:00")
    assert read_state(running.directory) == running.daemon.state


def test_each_daemon_gets_its_own_token(tmp_path: Path, socket_enabled: None) -> None:
    tokens: set[str] = set()
    for name in ("a", "b"):
        daemon = Daemon(FakeEngine(), DaemonConfig(), tmp_path / name)
        tokens.add(daemon.start().token)
        daemon.close()
    assert len(tokens) == 2


@posix_only
def test_a_loose_folder_is_tightened_when_the_daemon_starts(
    tmp_path: Path, socket_enabled: None
) -> None:
    directory = tmp_path / "state"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    daemon = Daemon(FakeEngine(), DaemonConfig(), directory)
    daemon.start()
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    daemon.close()


def test_the_state_file_goes_when_the_daemon_stops(running: Running) -> None:
    assert (running.directory / STATE_FILENAME).exists()
    running.client.shutdown()
    running.thread.join(timeout=3)
    assert not (running.directory / STATE_FILENAME).exists()


def test_a_second_daemon_refuses_to_start_beside_a_live_one(
    make_daemon: Callable[..., Running],
) -> None:
    first = make_daemon()
    second = Daemon(FakeEngine(), DaemonConfig(), first.directory)
    with pytest.raises(AlreadyRunningError):
        second.start()
    # The first is untouched.
    assert first.client.status()["pid"] == os.getpid()
    assert read_state(first.directory) == first.daemon.state


def test_a_stale_state_file_is_replaced(tmp_path: Path, socket_enabled: None) -> None:
    publish_state(tmp_path, _state())  # nothing listens on port 4242
    assert find_running(tmp_path) is None
    daemon = Daemon(FakeEngine(), DaemonConfig(), tmp_path)
    fresh = daemon.start()
    assert read_state(tmp_path) == fresh
    assert fresh.port != 4242
    daemon.close()


def test_a_second_writer_loses_the_race_for_the_file(tmp_path: Path) -> None:
    publish_state(tmp_path, _state(1))
    with pytest.raises(AlreadyRunningError):
        publish_state(tmp_path, _state(2))
    assert read_state(tmp_path) == _state(1)
    assert [p.name for p in tmp_path.iterdir()] == [STATE_FILENAME]  # no temp file left


def test_remove_state_only_removes_its_own_file_when_given_a_pid(tmp_path: Path) -> None:
    publish_state(tmp_path, _state(1))
    remove_state(tmp_path, pid=2)
    assert read_state(tmp_path) is not None
    remove_state(tmp_path, pid=1)
    assert read_state(tmp_path) is None
    remove_state(tmp_path, pid=1)  # nothing there: no error
    remove_state(tmp_path)


def test_remove_state_keeps_a_file_with_another_token(tmp_path: Path) -> None:
    publish_state(tmp_path, _state(1))
    remove_state(tmp_path, pid=1, token="other")
    assert read_state(tmp_path) is not None
    remove_state(tmp_path, token="tok")
    assert read_state(tmp_path) is None


def test_start_never_removes_the_file_of_a_daemon_that_started_meanwhile(
    tmp_path: Path, socket_enabled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_state(tmp_path, _state(1))  # stale: nothing answers on its port
    rival = StateFile(1, 4343, "rival-token", 2, "x")

    def stale_but_a_rival_publishes(_state: StateFile) -> bool:
        remove_state(tmp_path)
        publish_state(tmp_path, rival)
        return False

    monkeypatch.setattr("fish_audio_suite_daemon.runner._answers", stale_but_a_rival_publishes)
    daemon = Daemon(FakeEngine(), DaemonConfig(), tmp_path)
    with pytest.raises(AlreadyRunningError):
        daemon.start()
    daemon.close()
    assert read_state(tmp_path) == rival


def test_an_unreadable_state_file_reads_as_none(tmp_path: Path) -> None:
    (tmp_path / STATE_FILENAME).write_text("{not json")
    assert read_state(tmp_path) is None
    (tmp_path / STATE_FILENAME).write_text('{"port": 1}')
    assert read_state(tmp_path) is None
    assert read_state(tmp_path / "missing") is None


def test_a_daemon_that_answers_with_another_token_still_counts_as_running(
    make_daemon: Callable[..., Running],
) -> None:
    running = make_daemon()
    wrong = StateFile(1, running.port, "wrong-token", 1, "x")
    other = running.directory.parent / "other"
    publish_state(other, wrong)
    assert find_running(other) == wrong


@posix_only
def test_folder_problems_are_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert folder_problem(tmp_path / "absent") is None
    ensure_private_dir(tmp_path / "ok")
    assert folder_problem(tmp_path / "ok") is None
    (tmp_path / "ok").chmod(0o750)
    assert "open to other users (mode 0750)" in (folder_problem(tmp_path / "ok") or "")
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid + 1)
    assert "owned by another user" in (folder_problem(tmp_path / "ok") or "")
    with pytest.raises(StateFolderError):
        ensure_private_dir(tmp_path / "ok")


@posix_only
def test_a_symlinked_or_non_folder_state_path_is_refused(tmp_path: Path) -> None:
    real = ensure_private_dir(tmp_path / "real")
    (tmp_path / "link").symlink_to(real)
    assert "symbolic link" in (folder_problem(tmp_path / "link") or "")
    with pytest.raises(StateFolderError, match="symbolic link"):
        publish_state(tmp_path / "link", _state())
    assert read_state(real) is None
    (tmp_path / "file").write_text("")
    assert "not a folder" in (folder_problem(tmp_path / "file") or "")
    with pytest.raises(FileExistsError):
        ensure_private_dir(tmp_path / "file")


@posix_only
def test_publish_never_writes_through_a_planted_temp_link(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.write_text("")
    folder = ensure_private_dir(tmp_path / "state")
    (folder / f".{STATE_FILENAME}.1234.tmp").symlink_to(target)
    publish_state(folder, _state())
    assert target.read_text() == ""
    assert read_state(folder) == _state()


def test_start_before_serve_and_serve_before_start_are_errors(tmp_path: Path) -> None:
    daemon = Daemon(FakeEngine(), DaemonConfig(), tmp_path)
    with pytest.raises(RuntimeError, match="not started"):
        _ = daemon.state
    with pytest.raises(RuntimeError, match="start the daemon"):
        daemon.serve_forever()


def test_close_is_idempotent(tmp_path: Path, socket_enabled: None) -> None:
    engine = FakeEngine()
    daemon = Daemon(engine, DaemonConfig(), tmp_path)
    daemon.start()
    daemon.close()
    daemon.close()
    assert engine.closed
    assert read_state(tmp_path) is None


def test_the_idle_exit_ends_a_daemon_nobody_uses(tmp_path: Path, socket_enabled: None) -> None:
    daemon = Daemon(
        FakeEngine(), DaemonConfig(idle_exit_s=0.05), tmp_path, idle_poll_s=0.01, poll_s=0.01
    )
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert read_state(tmp_path) is None
