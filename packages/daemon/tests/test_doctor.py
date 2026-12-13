"""``doctor``: each check, its fix line, and no network."""

from __future__ import annotations

import socket
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from daemon_helpers import Running

from fish_audio_suite_daemon import doctor
from fish_audio_suite_daemon.cli import main


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("APPDATA", raising=False)  # on Windows it wins over XDG_CONFIG_HOME
    monkeypatch.setenv("FISH_API_KEY", "key")
    monkeypatch.setenv("FISH_VOICE_ID", "voice")
    return tmp_path


def _by_name(directory: Path) -> dict[str, doctor.Check]:
    return {check.name: check for check in doctor.run_checks(directory)}


def test_everything_in_order_passes(
    home: Path, running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor.importlib, "import_module", lambda _name: object())
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/usr/bin/uvx")
    monkeypatch.setattr(doctor.sys, "platform", "linux")
    checks = doctor.run_checks(running.directory)
    assert [c.name for c in checks] == [
        "PortAudio (sounddevice)",
        "uvx (plugin hooks)",
        "daemon.toml",
        "env file",
        "FISH_API_KEY",
        "voice id",
        "state folder",
        "user service",
        "daemon",
    ]
    assert all(c.ok and not c.fix for c in checks), checks


def test_a_missing_api_key_and_voice_each_fail_with_a_fix(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FISH_API_KEY")
    monkeypatch.delenv("FISH_VOICE_ID")
    checks = _by_name(home / "state")
    assert not checks["FISH_API_KEY"].ok
    assert "export FISH_API_KEY" in checks["FISH_API_KEY"].fix
    assert not checks["voice id"].ok
    assert "FISH_VOICE_ID" in checks["voice id"].fix
    assert "daemon.toml" in checks["voice id"].fix


def test_a_voice_id_in_daemon_toml_satisfies_the_check(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FISH_VOICE_ID")
    folder = home / "config" / "fish-voice"
    folder.mkdir(parents=True)
    (folder / "daemon.toml").write_text('voice_id = "from-file"')
    checks = _by_name(home / "state")
    assert checks["voice id"].ok
    assert checks["voice id"].detail == "from-file"
    assert checks["daemon.toml"].ok


def test_a_broken_config_file_fails_with_a_fix(home: Path) -> None:
    folder = home / "config" / "fish-voice"
    folder.mkdir(parents=True)
    (folder / "daemon.toml").write_text("listen_mode = 'push'")
    check = _by_name(home / "state")["daemon.toml"]
    assert not check.ok
    assert "listen_mode" in check.detail
    assert check.fix.startswith("fix or delete")


def test_missing_portaudio_fails_with_install_advice(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(_name: str) -> None:
        raise OSError("PortAudio library not found\nmore detail")

    monkeypatch.setattr(doctor.importlib, "import_module", missing)
    check = _by_name(home / "state")["PortAudio (sounddevice)"]
    assert not check.ok
    assert check.detail == "PortAudio library not found"
    assert "libportaudio2" in check.fix
    monkeypatch.setattr(
        doctor.importlib, "import_module", lambda _n: (_ for _ in ()).throw(ImportError())
    )
    assert _by_name(home / "state")["PortAudio (sounddevice)"].detail == "ImportError"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")
def test_an_open_state_folder_fails_with_chmod(home: Path) -> None:
    folder = home / "state"
    folder.mkdir()
    folder.chmod(0o755)
    check = _by_name(folder)["state folder"]
    assert not check.ok
    assert check.fix == f"chmod 700 {folder}"
    folder.chmod(0o700)
    assert _by_name(folder)["state folder"].ok
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_symlinked_state_folder_fails_without_a_chmod_fix(home: Path) -> None:
    (home / "real").mkdir(mode=0o700)
    (home / "state").symlink_to(home / "real")
    check = _by_name(home / "state")["state folder"]
    assert not check.ok
    assert "symbolic link" in check.detail
    assert "--state-dir" in check.fix


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")
def test_the_chmod_fix_quotes_the_folder_for_the_shell(home: Path) -> None:
    folder = home / "my state; x"
    folder.mkdir()
    folder.chmod(0o755)
    assert _by_name(folder)["state folder"].fix == f"chmod 700 '{folder}'"
    folder.chmod(0o700)


def test_a_daemon_of_another_protocol_gets_a_restart_fix(home: Path) -> None:
    from fish_audio_suite_daemon import StateFile
    from fish_audio_suite_daemon.state import publish_state

    publish_state(home / "state", StateFile(99, 1, "tok", 1, "x"))
    check = _by_name(home / "state")["daemon"]
    assert not check.ok
    assert "protocol 99" in check.detail
    assert "stop it with the fish-voice-daemon that started it" in check.fix


def test_a_missing_state_folder_is_fine_it_will_be_created(home: Path) -> None:
    check = _by_name(home / "state")["state folder"]
    assert check.ok
    assert "will be created" in check.detail


def test_no_daemon_fails_with_the_start_command(home: Path) -> None:
    check = _by_name(home / "state")["daemon"]
    assert not check.ok
    assert check.fix == "run: fish-voice-daemon start"


def test_the_command_prints_a_line_per_check_and_a_fix_per_failure(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("FISH_API_KEY")
    monkeypatch.setattr(doctor.importlib, "import_module", lambda _name: object())
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/usr/bin/uvx")
    assert main(["--state-dir", str(home / "state"), "doctor"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "ok    PortAudio (sounddevice): importable" in lines
    assert "FAIL  FISH_API_KEY: not set" in lines
    assert lines[lines.index("FAIL  FISH_API_KEY: not set") + 1].startswith("      fix: export")
    assert sum(line.startswith("      fix:") for line in lines) == 2  # the key and the daemon


def test_the_command_exits_0_when_everything_passes(
    home: Path,
    running: Running,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(doctor.importlib, "import_module", lambda _name: object())
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/usr/bin/uvx")
    assert main(["--state-dir", str(running.directory), "doctor"]) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_doctor_makes_no_network_calls_beyond_the_local_daemon(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # pytest-socket blocks every outbound connection in this suite; a check that tried one
    # would raise. This test pins that none reaches past the loopback daemon probe.
    attempts: list[object] = []
    real = socket.socket.connect

    def spy(self: socket.socket, address: object) -> None:
        attempts.append(address)
        real(self, address)  # type: ignore[arg-type]

    monkeypatch.setattr(socket.socket, "connect", spy)
    doctor.run_checks(home / "state")
    assert attempts == []


# -- the env file -----------------------------------------------------------------------------

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")


def _env_file(home: Path, text: str = "FISH_API_KEY=from-file\n", mode: int = 0o600) -> Path:
    folder = home / "config" / "fish-voice"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "daemon.env"
    path.write_text(text)
    path.chmod(mode)
    return path


def test_no_env_file_is_fine(home: Path) -> None:
    check = _by_name(home / "state")["env file"]
    assert check.ok
    assert "none" in check.detail


@posix_only
def test_a_user_only_env_file_passes_and_supplies_the_key(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FISH_API_KEY")
    path = _env_file(home)
    checks = _by_name(home / "state")
    assert checks["env file"].ok
    assert str(path) in checks["env file"].detail
    assert checks["FISH_API_KEY"].ok


@posix_only
@pytest.mark.parametrize("mode", [0o640, 0o604, 0o644])
def test_an_env_file_others_can_read_fails_with_a_chmod_and_is_not_loaded(
    home: Path, monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    monkeypatch.delenv("FISH_API_KEY")
    path = _env_file(home, mode=mode)
    checks = _by_name(home / "state")
    assert not checks["env file"].ok
    assert f"chmod 600 {path}" in checks["env file"].fix
    assert not checks["FISH_API_KEY"].ok  # a file it refuses supplies nothing


def test_a_missing_named_env_file_fails_with_a_fix(home: Path) -> None:
    folder = home / "config" / "fish-voice"
    folder.mkdir(parents=True)
    (folder / "daemon.toml").write_text('env_file = "missing.env"')
    check = _by_name(home / "state")["env file"]
    assert not check.ok
    assert "missing.env" in check.detail
    assert "daemon.toml" in check.fix


@posix_only
def test_an_env_file_that_is_not_text_fails_to_read(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FISH_API_KEY")
    folder = home / "config" / "fish-voice"
    folder.mkdir(parents=True)
    path = folder / "daemon.env"
    path.write_bytes(b"\xff\xfe\x00bad")
    path.chmod(0o600)
    checks = _by_name(home / "state")
    assert not checks["env file (read)"].ok
    assert not checks["FISH_API_KEY"].ok


@posix_only
def test_an_env_file_over_64_kib_fails_with_a_fix_that_names_the_limit(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FISH_API_KEY")
    _env_file(home, text="# padding\n" * 7000)
    check = _by_name(home / "state")["env file (read)"]
    assert not check.ok
    assert "64 KiB" in check.fix


@posix_only
def test_the_key_comes_from_the_env_file_the_check_looked_at(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The doctor is handed an environment that points at another config folder: the file it
    # checks there is the one it loads, not the default the process environment points at.
    monkeypatch.delenv("FISH_API_KEY")
    other = home / "other"
    _env_file(other)
    checks = {
        c.name: c
        for c in doctor.run_checks(home / "state", {"XDG_CONFIG_HOME": str(other / "config")})
    }
    assert str(other) in checks["env file"].detail
    assert checks["FISH_API_KEY"].ok


# -- audio devices, the macOS hint, uvx -------------------------------------------------------


class _Sounddevice:
    """A stand-in ``sounddevice`` that answers ``query_devices`` from a script."""

    def __init__(self, mic: Any, speaker: Any) -> None:
        self.answers = {"input": mic, "output": speaker}

    def query_devices(self, *, kind: str) -> Any:
        answer = self.answers[kind]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _with_devices(monkeypatch: pytest.MonkeyPatch, fake: Any) -> list[doctor.Check]:
    monkeypatch.setattr(doctor.importlib, "import_module", lambda _name: fake)
    return doctor._devices()  # pyright: ignore[reportPrivateUsage]


def test_the_default_microphone_and_speaker_are_named(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _Sounddevice({"name": "Built-in Mic"}, {"name": "Built-in Output"})
    (check,) = _with_devices(monkeypatch, fake)
    assert check.ok
    assert check.detail == "in: Built-in Mic; out: Built-in Output"


def test_a_bluetooth_headset_gets_a_warning_but_still_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _Sounddevice({"name": "AirPods Pro"}, {"name": "AirPods Pro"})
    (check,) = _with_devices(monkeypatch, fake)
    assert check.ok
    assert check.detail.count("AirPods Pro") == 3  # in, out, and the warning (named once)
    assert "phone-call quality" in check.detail


def test_a_bluetooth_speaker_with_a_built_in_microphone_gets_no_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _Sounddevice({"name": "Built-in Mic"}, {"name": "AirPods Pro"})
    (check,) = _with_devices(monkeypatch, fake)
    assert check.detail == "in: Built-in Mic; out: AirPods Pro"


def test_no_default_microphone_fails_with_a_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _Sounddevice(ValueError("No input device matching 'input'"), {"name": "out"})
    (check,) = _with_devices(monkeypatch, fake)
    assert not check.ok
    assert "No input device" in check.detail
    assert "sound settings" in check.fix


def test_a_portaudio_error_fails_the_device_check(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _Sounddevice(RuntimeError("PortAudio not initialized"), {"name": "out"})
    (check,) = _with_devices(monkeypatch, fake)
    assert not check.ok
    assert "PortAudio not initialized" in check.detail


def test_devices_say_nothing_when_portaudio_cannot_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_name: str) -> object:
        raise OSError("libportaudio.so.2: cannot open shared object file")

    monkeypatch.setattr(doctor.importlib, "import_module", missing)
    assert doctor._devices() == []  # pyright: ignore[reportPrivateUsage]
    assert _with_devices(monkeypatch, object()) == []  # an import with no query_devices


def test_the_microphone_permission_hint_is_for_macos_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor.sys, "platform", "linux")
    assert doctor._mic_permission() == []  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(doctor.sys, "platform", "darwin")
    (check,) = doctor._mic_permission()  # pyright: ignore[reportPrivateUsage]
    assert check.ok
    assert "Privacy & Security > Microphone" in check.detail


def test_uvx_on_the_path_passes_and_missing_fails_with_the_install_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/home/me/.local/bin/uvx")
    assert doctor._uvx().ok  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: None)
    check = doctor._uvx()  # pyright: ignore[reportPrivateUsage]
    assert not check.ok
    assert "astral.sh/uv" in check.fix
