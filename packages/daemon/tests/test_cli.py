"""The ``fish-voice-daemon`` command against a daemon on a real socket."""

from __future__ import annotations

import json
import os
import runpy
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from daemon_helpers import FakeEngine, Running, eventually, said

from fish_audio_suite_daemon import cli, launch, runner
from fish_audio_suite_daemon.cli import main
from fish_audio_suite_daemon.config import DaemonConfig
from fish_audio_suite_daemon.state import STATE_FILENAME, publish_state, read_state
from fish_audio_suite_voice import SpeakResult


def _free_port() -> int:
    """A loopback port nothing listens on: bound by the OS, then released."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _run(running: Running | Path, *args: str) -> int:
    directory = running.directory if isinstance(running, Running) else running
    return main(["--state-dir", str(directory), *args])


def test_status_prints_one_line(running: Running, capsys: pytest.CaptureFixture[str]) -> None:
    running.client.claim_floor("repo-a")
    assert _run(running, "status") == 0
    out = capsys.readouterr().out
    assert out.startswith("idle  pid ")
    assert "mode toggle" in out
    assert "voice voice-1" in out
    assert "floor repo-a" in out


def test_status_json_prints_the_raw_status(
    running: Running, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(running, "status", "--json") == 0
    assert json.loads(capsys.readouterr().out) == running.client.status()


def test_status_without_a_daemon_fails_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(tmp_path, "status") == 1
    assert "not running" in capsys.readouterr().err


def test_say_speaks_through_the_daemon(running: Running) -> None:
    assert _run(running, "say", "hello", "there") == 0
    assert running.engine.speak_calls == ["hello there"]


def test_say_final_is_skipped_after_the_session_spoke(running: Running) -> None:
    running.client.speak("Which file?", session="s1")
    assert _run(running, "say", "--session", "s1", "--final", "--", "-v is on.") == 0
    assert _run(running, "say", "--session", "s1", "--final", "--", "-v is on.") == 0
    assert running.engine.speak_calls == ["Which file?", "dash v is on."]


def test_say_exits_2_when_cut_off_and_1_on_an_error(
    running: Running, capsys: pytest.CaptureFixture[str]
) -> None:
    running.engine.spoken.put(SpeakResult(False, "hel", "barge_in"))
    assert _run(running, "say", "hello") == 2
    running.engine.spoken.put(SpeakResult(False, "", error="Fish refused"))
    assert _run(running, "say", "hello") == 1
    assert "Fish refused" in capsys.readouterr().err


def test_listen_prints_what_was_said(running: Running, capsys: pytest.CaptureFixture[str]) -> None:
    running.engine.heard.put(said("add a test"))
    assert _run(running, "listen", "--timeout", "2") == 0
    assert capsys.readouterr().out == "add a test\n"
    assert running.engine.listen_calls == [2.0]


def test_listen_exits_3_when_nothing_was_heard(
    running: Running, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(running, "listen", "--timeout", "0.02") == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "nothing heard" in captured.err


def test_a_daemon_error_is_one_line_on_stderr_and_exit_1(
    running: Running, capsys: pytest.CaptureFixture[str]
) -> None:
    from fish_audio_suite_voice import RecognitionError

    running.engine.heard.put(RecognitionError("Fish refused the key", fatal=True))
    assert _run(running, "listen") == 1
    assert capsys.readouterr().err == "fish-voice-daemon: Fish refused the key\n"


def test_stop_stops_speech_then_shuts_the_daemon_down(
    running: Running, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(running, "stop") == 0
    assert capsys.readouterr().out == "stopped\n"
    running.thread.join(timeout=3)
    assert not running.thread.is_alive()
    assert read_state(running.directory) is None
    assert running.engine.stops >= 1


def test_stop_with_no_daemon_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path, "stop") == 0
    assert capsys.readouterr().out == "not running\n"


def test_stop_removes_a_stale_state_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], socket_enabled: None
) -> None:
    from fish_audio_suite_daemon import StateFile
    from fish_audio_suite_daemon.state import publish_state

    publish_state(tmp_path, StateFile(1, _free_port(), "t", 1, "x"))
    assert _run(tmp_path, "stop") == 0
    assert "stale" in capsys.readouterr().out
    assert not (tmp_path / STATE_FILENAME).exists()


def test_stop_reports_a_daemon_that_is_slow_to_exit(
    running: Running, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_STOP_WAIT_S", 0.05)
    monkeypatch.setattr(running.daemon.service, "request_shutdown", lambda: {"shutting_down": True})
    assert _run(running, "stop") == 1
    assert "still shutting down" in capsys.readouterr().err


def test_a_daemon_error_other_than_unreachable_passes_through_stop(
    running: Running, capsys: pytest.CaptureFixture[str]
) -> None:
    from fish_audio_suite_daemon import StateFile
    from fish_audio_suite_daemon.state import publish_state, remove_state

    remove_state(running.directory)
    publish_state(running.directory, StateFile(1, running.port, "wrong", 1, "x"))
    assert _run(running, "stop") == 1
    assert "bearer token" in capsys.readouterr().err
    remove_state(running.directory)
    publish_state(running.directory, running.daemon.state)  # put it back for the teardown


# -- start and serve ---------------------------------------------------------------------


class FakeProcess:
    def __init__(self, exit_code: int | None, pid: int = -1) -> None:
        self._exit_code = exit_code
        self.pid = pid

    def poll(self) -> int | None:
        return self._exit_code


def test_start_spawns_a_detached_serve_and_prints_the_port(
    make_daemon: Callable[..., Running],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    started: list[Running] = []
    commands: list[tuple[list[str], dict[str, Any]]] = []

    def popen(command: list[str], **kwargs: Any) -> FakeProcess:
        commands.append((command, kwargs))
        started.append(make_daemon())  # the spawned process would be up by now
        return FakeProcess(None, pid=os.getpid())  # an in-process daemon publishes this pid

    monkeypatch.setattr(subprocess, "Popen", popen)
    directory = tmp_path / "state"
    assert (
        main(
            [
                "--state-dir",
                str(directory),
                "start",
                "--listen-mode",
                "always-on",
                "--idle-exit",
                "30",
            ]
        )
        == 0
    )
    command, kwargs = commands[0]
    assert command[1:] == [
        "-m",
        "fish_audio_suite_daemon",
        "--state-dir",
        str(directory),
        "serve",
        "--listen-mode",
        "always-on",
        "--idle-exit",
        "30.0",
    ]
    if sys.platform == "win32":
        assert kwargs["creationflags"] & 0x200  # CREATE_NEW_PROCESS_GROUP
    else:
        assert kwargs["start_new_session"] is True
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert f"started on port {started[0].port}" in capsys.readouterr().out
    assert (directory / "daemon.log").exists()


def test_start_passes_an_env_file_on_to_serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []

    def popen(command: list[str], **_kwargs: Any) -> FakeProcess:
        commands.append(command)
        return FakeProcess(3)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    env_file = tmp_path / "keys.env"
    env_file.write_text("FISH_API_KEY=k\n")
    env_file.chmod(0o600)
    main(["--state-dir", str(tmp_path / "s"), "start", "--env-file", str(env_file)])
    assert commands[0][-2:] == ["--env-file", str(env_file)]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")
def test_start_refuses_an_env_file_others_can_read_before_spawning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("spawned"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    env_file = tmp_path / "keys.env"
    env_file.write_text("FISH_API_KEY=k\n")
    env_file.chmod(0o644)
    assert main(["--state-dir", str(tmp_path / "s"), "start", "--env-file", str(env_file)]) == 1
    assert "can be read by other users" in capsys.readouterr().err


def test_serve_hands_the_env_file_to_the_voice_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[DaemonConfig] = []
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(runner, "serve", lambda config, _directory: seen.append(config) or 0)
    assert main(["--state-dir", str(tmp_path), "serve", "--env-file", "keys.env"]) == 0
    assert seen[-1].env_file == (Path.cwd() / "keys.env")


def test_start_when_a_daemon_runs_does_not_spawn_another(
    running: Running, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("spawned a second daemon"))
    assert _run(running, "start") == 0
    assert f"already running on port {running.port}" in capsys.readouterr().out


def test_start_replaces_a_daemon_running_other_code(
    running: Running,
    make_daemon: Callable[..., Running],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    replacement: list[Running] = []

    def popen(_command: list[str], **_kwargs: Any) -> FakeProcess:
        assert read_state(running.directory) is None  # the old daemon went first
        replacement.append(make_daemon())
        return FakeProcess(None, pid=os.getpid())

    monkeypatch.setattr(launch, "read_build", lambda: "0.4.0+newcode")
    monkeypatch.setattr(subprocess, "Popen", popen)
    assert _run(running, "start") == 0
    running.thread.join(timeout=3)
    assert not running.thread.is_alive()
    assert f"started on port {replacement[0].port}" in capsys.readouterr().out
    replacement[0].daemon.request_stop()  # first, so the teardown finds the folder empty
    replacement[0].thread.join(timeout=3)


def test_start_keeps_a_daemon_running_this_code(
    running: Running, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert running.client.status()["build"] == launch.read_build()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("replaced the daemon"))
    assert _run(running, "start") == 0
    assert "already running" in capsys.readouterr().out


def test_start_reports_an_old_daemon_that_will_not_stop(
    running: Running, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(launch, "read_build", lambda: "0.4.0+newcode")
    monkeypatch.setattr(launch, "REPLACE_WAIT_S", 0.05)
    monkeypatch.setattr(running.daemon.service, "request_shutdown", lambda: {"shutting_down": True})
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("spawned beside it"))
    assert _run(running, "start") == 1
    assert "runs old code and did not stop" in capsys.readouterr().err


def test_start_that_lost_a_race_reports_the_daemon_that_won(
    make_daemon: Callable[..., Running],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    winner: list[Running] = []

    def popen(_command: list[str], **_kwargs: Any) -> FakeProcess:
        winner.append(make_daemon())  # another start's daemon, not this child
        return FakeProcess(None, pid=os.getpid() + 1)

    monkeypatch.setattr(subprocess, "Popen", popen)
    assert main(["--state-dir", str(tmp_path / "state"), "start"]) == 0
    assert f"already running on port {winner[0].port}" in capsys.readouterr().out


def test_start_reports_a_daemon_that_died(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: FakeProcess(3))
    assert main(["--state-dir", str(tmp_path / "s"), "start"]) == 1
    assert "did not start; see" in capsys.readouterr().err


def test_start_gives_up_after_its_wait(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: FakeProcess(None))
    monkeypatch.setattr(launch, "START_WAIT_S", 0.05)
    assert main(["--state-dir", str(tmp_path / "s"), "start"]) == 1
    assert "did not start" in capsys.readouterr().err


def test_serve_runs_until_asked_to_shut_down(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, socket_enabled: None
) -> None:
    engine = FakeEngine()
    monkeypatch.setattr(runner, "VoiceEngine", lambda _config: engine)
    monkeypatch.setattr(runner, "voice_config", lambda _config: None)
    handlers = {name: signal.getsignal(name) for name in (signal.SIGINT, signal.SIGTERM)}
    directory = tmp_path / "state"

    def stop_when_up() -> None:
        from fish_audio_suite_daemon import DaemonClient

        # A slow runner can take seconds to start the daemon; giving up here leaves it
        # serving until pytest's timeout, so wait as long as that allows.
        state = eventually(lambda: read_state(directory), timeout=45.0)
        DaemonClient.from_file(state).shutdown()

    thread = threading.Thread(target=stop_when_up)
    thread.start()
    try:
        assert main(["--state-dir", str(directory), "serve", "--listen-mode", "always-on"]) == 0
        # The signal handlers the daemon installed ask it to stop the same way.
        installed = signal.getsignal(signal.SIGTERM)
        assert callable(installed)
        installed(signal.SIGTERM, None)
    finally:
        thread.join(timeout=5)
        for name, handler in handlers.items():
            signal.signal(name, handler)
    assert engine.closed
    assert read_state(directory) is None


def test_serve_refuses_beside_a_running_daemon(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = FakeEngine()
    monkeypatch.setattr(runner, "VoiceEngine", lambda _config: engine)
    monkeypatch.setattr(runner, "voice_config", lambda _config: None)
    assert runner.serve(DaemonConfig(), running.directory) == 1
    assert engine.closed
    assert running.client.status()["state"] == "idle"


def test_python_dash_m_runs_the_command(
    running: Running, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["fish-voice-daemon", "--state-dir", str(running.directory), "status"]
    )
    with pytest.raises(SystemExit) as raised:
        runpy.run_module("fish_audio_suite_daemon", run_name="__main__")
    assert raised.value.code == 0
    assert "idle" in capsys.readouterr().out


def test_a_state_folder_named_start_is_passed_to_serve_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []

    def popen(command: list[str], **_kwargs: Any) -> FakeProcess:
        commands.append(command)
        return FakeProcess(3)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.chdir(tmp_path)
    assert main(["--state-dir", "start", "start"]) == 1
    assert commands[0][3:] == ["--state-dir", "start", "serve"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")
def test_stop_refuses_a_state_folder_others_can_open(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], socket_enabled: None
) -> None:
    from fish_audio_suite_daemon import StateFile
    from fish_audio_suite_daemon.state import publish_state

    publish_state(tmp_path / "s", StateFile(1, _free_port(), "t", 1, "x"))
    (tmp_path / "s").chmod(0o777)
    assert main(["--state-dir", str(tmp_path / "s"), "stop"]) == 1
    assert "refusing the state folder" in capsys.readouterr().err
    assert (tmp_path / "s" / STATE_FILENAME).exists()  # left alone
    (tmp_path / "s").chmod(0o700)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_start_refuses_a_symlinked_state_folder_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "real").mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(tmp_path / "real")
    monkeypatch.setattr(launch, "find_running", lambda _d: pytest.fail("read the state file"))
    assert main(["--state-dir", str(tmp_path / "link"), "start"]) == 1
    assert "symbolic link" in capsys.readouterr().err


def test_serve_releases_the_engine_when_the_state_file_cannot_be_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, socket_enabled: None
) -> None:
    engine = FakeEngine()
    monkeypatch.setattr(runner, "VoiceEngine", lambda _config: engine)
    monkeypatch.setattr(runner, "voice_config", lambda _config: None)

    def refuse(_directory: Path, _state: object) -> Path:
        raise PermissionError("read-only folder")

    monkeypatch.setattr(runner, "publish_state", refuse)
    with pytest.raises(PermissionError):
        runner.serve(DaemonConfig(), tmp_path / "state")
    assert engine.closed


# -- hook commands: play and hush ----------------------------------------------------------


def test_play_asks_the_daemon_for_the_sound(
    running: Running, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(running, "play", "attention") == 0
    eventually(lambda: running.engine.played)
    assert capsys.readouterr() == ("", "")


def test_play_with_no_daemon_exits_0_quickly_and_silently(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    started = time.monotonic()
    assert main(["--state-dir", str(tmp_path / "nothing"), "play", "done"]) == 0
    assert time.monotonic() - started < 0.3
    assert capsys.readouterr() == ("", "")


def test_play_with_a_stale_state_file_exits_0(
    make_daemon: Callable[..., Running], capsys: pytest.CaptureFixture[str]
) -> None:
    running = make_daemon()
    running.daemon.request_stop()
    running.thread.join(timeout=5)
    publish_state(running.directory, replace(running.daemon.state, port=_free_port()))
    assert _run(running.directory, "play", "error") == 0
    assert capsys.readouterr() == ("", "")
    (running.directory / STATE_FILENAME).unlink()


def test_play_with_an_unsafe_state_folder_exits_0(tmp_path: Path) -> None:
    folder = tmp_path / "open"
    folder.mkdir(mode=0o755)
    folder.chmod(0o755)
    assert main(["--state-dir", str(folder), "play", "ready"]) == 0


@pytest.mark.parametrize("command", [["play", "done"], ["hush"]])
def test_a_hook_exits_0_on_a_reply_that_is_not_json(
    running: Running, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    def garbled(*_args: object, **_kwargs: object) -> object:
        raise json.JSONDecodeError("Expecting value", "<html>", 0)

    monkeypatch.setattr(cli.DaemonClient, "_request", garbled)
    assert _run(running, *command) == 0


def test_play_rejects_a_sound_it_does_not_have(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--state-dir", str(tmp_path), "play", "kazoo"])
    assert caught.value.code == 2


def test_hush_stops_the_speech_and_leaves_the_daemon_running(running: Running) -> None:
    running.client.arm()
    assert running.client.status()["armed"] is True
    assert _run(running, "hush") == 0
    assert running.engine.stops >= 1
    assert running.client.status()["armed"] is False  # a toggle listen ends with it
    assert running.client.status()["pid"]  # and the daemon still answers


def test_hush_with_a_session_stops_only_that_session(running: Running) -> None:
    running.client.claim_floor("a")
    running.client.arm()
    assert _run(running, "hush", "--session", "b") == 0
    assert running.client.status()["armed"] is True  # b does not hold the floor
    assert running.engine.stops == 0
    assert _run(running, "hush", "--session", "a") == 0
    eventually(lambda: running.client.status()["armed"] is False)
    assert running.engine.stops == 0


def test_hush_with_a_blank_session_stops_everything(running: Running) -> None:
    running.client.arm()
    assert _run(running, "hush", "--session", " ") == 0
    assert running.engine.stops >= 1
    assert running.client.status()["armed"] is False


def test_hush_with_no_daemon_exits_0(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--state-dir", str(tmp_path / "nothing"), "hush"]) == 0
    assert capsys.readouterr() == ("", "")


class _Stdin:
    """Stands in for ``sys.stdin``: bytes on ``buffer``, or a read that never returns."""

    def __init__(self, data: bytes | None) -> None:
        self.buffer = self
        self._data = data
        self._never = threading.Event()

    def read(self, size: int = -1) -> bytes:
        if self._data is None:
            self._never.wait(30)  # a hook whose stdin never closes
            return b""
        return self._data[:size] if size >= 0 else self._data


def test_hush_from_a_hook_stops_the_session_named_in_its_input(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    running.client.claim_floor("a")
    running.client.arm()
    event = {"hook_event_name": "Interrupt", "session_id": "b", "parent_session_id": "a"}
    monkeypatch.setattr(sys, "stdin", _Stdin(json.dumps(event).encode()))
    assert _run(running, "hush", "--hook-stdin") == 0
    assert running.client.status()["armed"] is True  # only b was hushed, and a holds the floor
    assert running.engine.stops == 0


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not json",
        b"[1]",
        b'{"session_id": 7}',
        b'{"session_id": "  "}',
        b"\xff\xfe",
        b"[" * 200_000,  # nested too deep for json: RecursionError
    ],
)
def test_hush_from_a_hook_without_a_session_hushes_everything(
    running: Running, monkeypatch: pytest.MonkeyPatch, data: bytes
) -> None:
    running.client.arm()
    monkeypatch.setattr(sys, "stdin", _Stdin(data))
    assert _run(running, "hush", "--hook-stdin") == 0
    assert running.engine.stops >= 1
    assert running.client.status()["armed"] is False


def test_hush_from_a_hook_whose_stdin_never_closes_still_hushes_soon(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_HOOK_STDIN_S", 0.05)
    monkeypatch.setattr(sys, "stdin", _Stdin(None))
    started = time.monotonic()
    assert _run(running, "hush", "--hook-stdin") == 0
    assert time.monotonic() - started < 2
    assert running.engine.stops >= 1


def test_hush_from_a_hook_with_no_stdin_or_too_much_hushes_everything(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stdin", None)
    assert _run(running, "hush", "--hook-stdin") == 0
    monkeypatch.setattr(cli, "_HOOK_STDIN_BYTES", 8)
    monkeypatch.setattr(sys, "stdin", _Stdin(b'{"session_id": "b"}'))
    assert cli._hook_session(sys.stdin) is None  # pyright: ignore[reportPrivateUsage]
    running.client.claim_floor("a")
    running.client.arm()
    assert _run(running, "hush", "--hook-stdin") == 0
    assert running.client.status()["armed"] is False  # everything: a hush of b alone keeps a's
