"""``DaemonClient``: finding the daemon, and what it raises when it cannot."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from daemon_helpers import Running

from fish_audio_suite_daemon import DaemonClient, DaemonError, StateFile
from fish_audio_suite_daemon.state import publish_state


def test_from_state_reads_the_state_file(running: Running) -> None:
    client = DaemonClient.from_state(running.directory)
    assert client.status()["pid"] == running.daemon.state.pid


def test_from_state_without_a_daemon_says_it_is_not_running(tmp_path: Path) -> None:
    with pytest.raises(DaemonError) as raised:
        DaemonClient.from_state(tmp_path)
    assert raised.value.code == "not_running"
    assert raised.value.status == 0


def test_from_state_defaults_to_the_users_state_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with pytest.raises(DaemonError, match="not running"):
        DaemonClient.from_state()


def test_another_protocol_version_is_refused(tmp_path: Path) -> None:
    publish_state(tmp_path, StateFile(99, 1, "t", 1, "x"))
    with pytest.raises(DaemonError) as raised:
        DaemonClient.from_state(tmp_path)
    assert raised.value.code == "protocol"


def test_a_dead_port_is_unreachable(socket_enabled: None) -> None:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(DaemonError) as raised:
        DaemonClient(port, "t", timeout_s=1).status()
    assert (raised.value.code, raised.value.status) == ("unreachable", 0)
    with pytest.raises(DaemonError, match="event stream"):
        next(DaemonClient(port, "t").events())


def test_a_wrong_token_is_a_401_with_the_daemons_code(running: Running) -> None:
    with pytest.raises(DaemonError) as raised:
        DaemonClient(running.port, "wrong").status()
    assert (raised.value.status, raised.value.code) == (401, "unauthorized")
    with pytest.raises(DaemonError) as events:
        next(DaemonClient(running.port, "wrong").events())
    assert events.value.status == 401


def test_every_method_reaches_its_route(running: Running) -> None:
    client = running.client
    assert client.speak("x", wait=False) == {"accepted": True}
    assert client.set_voice("v2")["voice_id"] == "v2"
    assert client.claim_floor("s") == {"floor": "s"}
    assert client.mute(True) == {"muted": True}
    assert client.mute(False) == {"muted": False}
    assert client.set_listen_mode("always-on") == {"listen_mode": "always-on", "armed": False}
    assert client.disarm() == {"armed": False}
    assert client.stop() == {"stopped": True}


def test_an_error_body_that_is_not_json_still_raises_a_daemon_error() -> None:
    import io
    import urllib.error

    error = urllib.error.HTTPError("http://x", 502, "Bad Gateway", {}, io.BytesIO(b"<html>"))  # type: ignore[arg-type]
    result = DaemonClient._error(error)  # pyright: ignore[reportPrivateUsage]
    assert (result.status, result.code, str(result)) == (502, "error", "Bad Gateway")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")
def test_from_state_refuses_a_folder_other_users_can_write(tmp_path: Path) -> None:
    publish_state(tmp_path / "state", StateFile(1, 1, "t", 1, "x"))
    (tmp_path / "state").chmod(0o777)
    with pytest.raises(DaemonError) as raised:
        DaemonClient.from_state(tmp_path / "state")
    assert raised.value.code == "unsafe_state"
    (tmp_path / "state").chmod(0o700)
    (tmp_path / "link").symlink_to(tmp_path / "state")
    with pytest.raises(DaemonError, match="symbolic link"):
        DaemonClient.from_state(tmp_path / "link")
