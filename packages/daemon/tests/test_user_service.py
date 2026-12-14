"""The user service: the unit and plist it writes, and the commands it runs (all mocked)."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from fish_audio_suite_daemon import doctor, user_service
from fish_audio_suite_daemon.cli import main

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the service files are POSIX")


class FakeRun:
    """Stands in for ``user_service._run``: writes down each command, answers from a script."""

    def __init__(self, answers: dict[str, subprocess.CompletedProcess[str]] | None = None) -> None:
        self.commands: list[list[str]] = []
        self.answers = answers or {}

    def __call__(self, command: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(command))
        for needle, answer in self.answers.items():
            if needle in " ".join(command):
                return answer
        return subprocess.CompletedProcess(command, 0, "", "")


def _done(code: int = 0, out: str = "", err: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, out, err)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    return {"HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / ".config")}


def _env_file(home: dict[str, str], mode: int = 0o600) -> Path:
    path = Path(home["XDG_CONFIG_HOME"]) / "fish-voice" / "daemon.env"
    path.parent.mkdir(parents=True)
    path.write_text("FISH_API_KEY=k\n")
    path.chmod(mode)
    return path


def test_the_linux_plan_runs_this_interpreter_with_the_env_file(home: dict[str, str]) -> None:
    service = user_service.plan(home, platform="linux")
    assert service.kind == "systemd"
    assert (
        service.path
        == Path(home["HOME"]) / ".config" / "systemd" / "user" / "fish-voice-daemon.service"
    )
    assert service.command == (
        sys.executable,
        "-m",
        "fish_audio_suite_daemon",
        "serve",
        "--env-file",
        str(Path(home["HOME"]) / ".config" / "fish-voice" / "daemon.env"),
    )


@posix_only
def test_the_plan_forwards_an_env_file_and_a_state_folder(home: dict[str, str]) -> None:
    service = user_service.plan(
        home, env_file=Path("/secure/k.env"), state_dir=Path("/run/me"), platform="linux"
    )
    assert service.command[3:] == ("--state-dir", "/run/me", "serve", "--env-file", "/secure/k.env")


def test_the_macos_plan_is_a_launch_agent(home: dict[str, str]) -> None:
    service = user_service.plan(home, platform="darwin")
    assert service.kind == "launchd"
    assert service.path == (
        Path(home["HOME"]) / "Library" / "LaunchAgents" / "sh.kzn.fish-voice-daemon.plist"
    )


def test_windows_has_no_plan_and_rendering_says_so(home: dict[str, str]) -> None:
    service = user_service.plan(home, platform="win32")
    assert (service.kind, service.path) == ("unsupported", None)
    with pytest.raises(user_service.ServiceError, match="not supported"):
        user_service.render(service)
    with pytest.raises(user_service.ServiceError, match="not supported"):
        user_service.install(service)
    with pytest.raises(user_service.ServiceError, match="not supported"):
        user_service.uninstall(service)
    assert not user_service.status(service).installed


@posix_only
def test_the_unit_runs_serve_and_restarts_on_failure(home: dict[str, str]) -> None:
    text = user_service.render(user_service.plan(home, platform="linux"))
    assert "[Service]" in text
    assert f"ExecStart={sys.executable} -m fish_audio_suite_daemon serve --env-file " in text
    assert "Restart=on-failure" in text
    assert "WantedBy=default.target" in text
    assert "FISH_API_KEY" not in text  # the key lives in the env file, never in the unit


@posix_only
def test_the_unit_carries_the_portaudio_folder_the_nixos_wrapper_found(
    home: dict[str, str],
) -> None:
    env = {**home, "_FISH_VOICE_PORTAUDIO_DIR": "/nix/store/abc-portaudio/lib"}
    text = user_service.render(user_service.plan(env, platform="linux"))
    assert "Environment=LD_LIBRARY_PATH=/nix/store/abc-portaudio/lib\n" in text
    assert text.index("Environment=") < text.index("ExecStart=")


@posix_only
def test_off_nixos_the_unit_sets_no_library_path(home: dict[str, str]) -> None:
    text = user_service.render(user_service.plan(home, platform="linux"))
    assert "Environment=" not in text


@posix_only
def test_a_path_with_spaces_or_percent_is_quoted_for_systemd(home: dict[str, str]) -> None:
    service = user_service.plan(home, env_file=Path("/my keys/100%/d$.env"), platform="linux")
    text = user_service.render(service)
    assert '"/my keys/100%%/d$$.env"' in text


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_a_path_with_a_line_break_is_refused_not_written_into_the_file(
    home: dict[str, str], platform: str
) -> None:
    # A newline in ExecStart would end the line, and the rest would become a unit line.
    service = user_service.plan(
        home, env_file=Path("/k.env\nExecStartPre=/bin/sh -c id"), platform=platform
    )
    with pytest.raises(user_service.ServiceError, match="control character"):
        user_service.render(service, home)


@posix_only
def test_the_plist_is_valid_and_keeps_the_agent_alive(home: dict[str, str]) -> None:
    service = user_service.plan(home, platform="darwin")
    parsed = plistlib.loads(user_service.render(service, home).encode())
    assert parsed["Label"] == "sh.kzn.fish-voice-daemon"
    assert parsed["ProgramArguments"][:3] == [sys.executable, "-m", "fish_audio_suite_daemon"]
    assert parsed["ProgramArguments"][-2] == "--env-file"
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["StandardErrorPath"].endswith("Library/Logs/fish-voice-daemon.log")


@posix_only
def test_install_on_linux_writes_the_unit_then_reloads_enables_and_restarts(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _env_file(home)
    run = FakeRun()
    monkeypatch.setattr(user_service, "_run", run)
    service = user_service.plan(home, platform="linux")
    assert service.path is not None
    message = user_service.install(service, home)
    assert service.path.read_text() == user_service.render(service)
    assert run.commands == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "fish-voice-daemon.service"],
        # restart, so a reinstall replaces a running daemon's command line and env file
        ["systemctl", "--user", "restart", "fish-voice-daemon.service"],
    ]
    assert str(service.path) in message


@posix_only
def test_install_on_macos_boots_the_agent_out_then_in(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _env_file(home)
    run = FakeRun({"bootout": _done(5)})  # not loaded yet: ignored
    monkeypatch.setattr(user_service, "_run", run)
    service = user_service.plan(home, platform="darwin")
    assert service.path is not None
    user_service.install(service, home)
    uid = os.getuid()
    assert run.commands == [
        ["launchctl", "bootout", f"gui/{uid}/sh.kzn.fish-voice-daemon"],
        ["launchctl", "bootstrap", f"gui/{uid}", str(service.path)],
    ]
    assert plistlib.loads(service.path.read_bytes())["Label"] == "sh.kzn.fish-voice-daemon"


@posix_only
def test_install_refuses_a_missing_or_open_env_file_and_writes_nothing(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(user_service, "_run", FakeRun())
    service = user_service.plan(home, platform="linux")
    assert service.path is not None
    with pytest.raises(user_service.ServiceError, match="cannot read"):
        user_service.install(service, home)
    _env_file(home, mode=0o644)
    with pytest.raises(user_service.ServiceError, match="can be read by other users"):
        user_service.install(service, home)
    assert not service.path.exists()


@posix_only
def test_a_failing_systemctl_is_reported_with_its_message(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _env_file(home)
    monkeypatch.setattr(
        user_service, "_run", FakeRun({"enable": _done(1, err="Failed to connect to bus\n")})
    )
    with pytest.raises(user_service.ServiceError, match="enable failed: Failed to connect"):
        user_service.install(user_service.plan(home, platform="linux"), home)


@posix_only
def test_a_failure_with_no_message_still_says_the_exit_status(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _env_file(home)
    monkeypatch.setattr(user_service, "_run", FakeRun({"reload": _done(3)}))
    with pytest.raises(user_service.ServiceError, match="exit 3"):
        user_service.install(user_service.plan(home, platform="linux"), home)


@posix_only
def test_uninstall_stops_removes_and_reloads(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _env_file(home)
    run = FakeRun()
    monkeypatch.setattr(user_service, "_run", run)
    service = user_service.plan(home, platform="linux")
    assert service.path is not None
    assert user_service.uninstall(service) == "not installed"
    user_service.install(service, home)
    run.commands.clear()
    assert "removed" in user_service.uninstall(service)
    assert not service.path.exists()
    assert run.commands == [
        ["systemctl", "--user", "disable", "--now", "fish-voice-daemon.service"],
        ["systemctl", "--user", "daemon-reload"],
    ]


@posix_only
def test_uninstall_keeps_the_unit_when_systemd_cannot_stop_it(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = FakeRun({"disable": _done(1, err="Failed to connect to bus\n")})
    monkeypatch.setattr(user_service, "_run", run)
    service = user_service.plan(home, platform="linux")
    assert service.path is not None
    service.path.parent.mkdir(parents=True)
    service.path.write_text("x")
    with pytest.raises(user_service.ServiceError, match="disable --now failed: Failed to connect"):
        user_service.uninstall(service)
    assert service.path.exists()


@posix_only
def test_uninstall_on_macos_keeps_the_plist_when_a_loaded_agent_will_not_stop(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = FakeRun({"bootout": _done(5, err="Boot-out failed: 5: Input/output error\n")})
    monkeypatch.setattr(user_service, "_run", run)
    service = user_service.plan(home, platform="darwin")
    assert service.path is not None
    service.path.parent.mkdir(parents=True)
    service.path.write_text("x")
    with pytest.raises(user_service.ServiceError, match="bootout failed: Boot-out failed: 5"):
        user_service.uninstall(service)
    assert service.path.exists()


@posix_only
def test_uninstall_on_macos_removes_the_plist_of_an_agent_that_was_not_loaded(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = FakeRun({"bootout": _done(113), "print": _done(113)})
    monkeypatch.setattr(user_service, "_run", run)
    service = user_service.plan(home, platform="darwin")
    assert service.path is not None
    service.path.parent.mkdir(parents=True)
    service.path.write_text("x")
    assert "removed" in user_service.uninstall(service)
    assert not service.path.exists()


@posix_only
def test_uninstall_on_macos_boots_the_agent_out(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = FakeRun()
    monkeypatch.setattr(user_service, "_run", run)
    service = user_service.plan(home, platform="darwin")
    assert service.path is not None
    service.path.parent.mkdir(parents=True)
    service.path.write_text("x")
    user_service.uninstall(service)
    assert run.commands == [["launchctl", "bootout", f"gui/{os.getuid()}/sh.kzn.fish-voice-daemon"]]
    assert not service.path.exists()


@posix_only
def test_status_reports_not_installed_installed_and_what_the_manager_says(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = FakeRun({"is-enabled": _done(0, "enabled\n"), "is-active": _done(0, "active\n")})
    monkeypatch.setattr(user_service, "_run", run)
    service = user_service.plan(home, platform="linux")
    assert service.path is not None
    assert user_service.status(service) == user_service.ServiceStatus(False, "not installed")
    service.path.parent.mkdir(parents=True)
    service.path.write_text("x")
    found = user_service.status(service)
    assert found.installed
    assert found.detail.endswith("(enabled, active)")


@posix_only
def test_status_on_macos_says_loaded_or_not(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    service = user_service.plan(home, platform="darwin")
    assert service.path is not None
    service.path.parent.mkdir(parents=True)
    service.path.write_text("x")
    monkeypatch.setattr(user_service, "_run", FakeRun())
    assert user_service.status(service).detail.endswith("(loaded)")
    monkeypatch.setattr(user_service, "_run", FakeRun({"print": _done(113)}))
    assert user_service.status(service).detail.endswith("(not loaded)")


@posix_only
def test_status_survives_a_missing_service_manager(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(_command: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("systemctl")

    monkeypatch.setattr(user_service, "_run", missing)
    service = user_service.plan(home, platform="linux")
    assert service.path is not None
    service.path.parent.mkdir(parents=True)
    service.path.write_text("x")
    assert user_service.status(service).detail.endswith("(manager did not answer)")


def test_the_real_runner_captures_output() -> None:
    done = user_service._run([sys.executable, "-c", "print('hi')"])  # pyright: ignore[reportPrivateUsage]
    assert (done.returncode, done.stdout.strip()) == (0, "hi")


# -- the command ------------------------------------------------------------------------------


@posix_only
def test_service_install_print_shows_the_unit_and_installs_nothing(
    home: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(user_service, "_run", lambda _c: pytest.fail("ran a command"))
    monkeypatch.setattr(user_service.sys, "platform", "linux")
    assert main(["--state-dir", str(tmp_path / "s"), "service", "install", "--print"]) == 0
    out, err = capsys.readouterr()
    assert "ExecStart=" in out
    assert f"--state-dir {tmp_path / 's'} serve --env-file" in out
    assert "would write" in err
    assert not (tmp_path / ".config" / "systemd").exists()


def test_service_install_print_shows_the_plist_on_macos(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(user_service.sys, "platform", "darwin")
    assert main(["service", "install", "--print"]) == 0
    assert "<key>Label</key>" in capsys.readouterr().out


@posix_only
def test_service_install_status_and_uninstall_run_end_to_end(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = _env_file(home)
    run = FakeRun({"is-enabled": _done(0, "enabled\n"), "is-active": _done(0, "active\n")})
    monkeypatch.setattr(user_service, "_run", run)
    monkeypatch.setattr(user_service.sys, "platform", "linux")
    assert main(["service", "status"]) == 1
    assert "not installed" in capsys.readouterr().out
    assert main(["service", "install", "--env-file", str(keys)]) == 0
    assert "installed and started" in capsys.readouterr().out
    assert main(["service", "status"]) == 0
    assert "enabled, active" in capsys.readouterr().out
    assert main(["service", "uninstall"]) == 0
    assert "removed" in capsys.readouterr().out


@posix_only
def test_service_install_uses_the_env_file_daemon_toml_names(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = Path(home["HOME"]) / "secure" / "k.env"
    keys.parent.mkdir()
    keys.write_text("FISH_API_KEY=k\n")
    keys.chmod(0o600)
    folder = Path(home["XDG_CONFIG_HOME"]) / "fish-voice"
    folder.mkdir(parents=True)
    (folder / "daemon.toml").write_text(f'env_file = "{keys}"')
    monkeypatch.setattr(user_service, "_run", FakeRun())
    monkeypatch.setattr(user_service.sys, "platform", "linux")
    assert main(["service", "install"]) == 0
    unit = Path(home["XDG_CONFIG_HOME"]) / "systemd" / "user" / "fish-voice-daemon.service"
    assert f"--env-file {keys}" in unit.read_text()


def test_service_on_windows_says_it_is_not_supported_yet(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(user_service.sys, "platform", "win32")
    for action in (["install"], ["install", "--print"], ["uninstall"], ["status"]):
        assert main(["service", *action]) == 1
        assert "not supported on this platform yet" in capsys.readouterr().err


@posix_only
def test_a_service_error_is_one_line_on_stderr_and_exit_1(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(user_service.sys, "platform", "linux")
    assert main(["service", "install"]) == 1  # no env file yet
    assert capsys.readouterr().err.startswith("fish-voice-daemon: cannot read")


# -- the doctor line --------------------------------------------------------------------------


def test_doctor_reports_whether_the_service_is_installed(
    home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(user_service.sys, "platform", "linux")
    check = doctor._service(home)  # pyright: ignore[reportPrivateUsage]
    assert check.ok
    assert "not installed" in check.detail
    service = user_service.plan(home)
    assert service.path is not None
    service.path.parent.mkdir(parents=True)
    service.path.write_text("x")
    assert doctor._service(home).detail == f"installed: {service.path}"  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(user_service.sys, "platform", "win32")
    assert "not supported" in doctor._service(home).detail  # pyright: ignore[reportPrivateUsage]
