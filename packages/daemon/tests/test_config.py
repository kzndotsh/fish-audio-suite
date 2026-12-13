"""``daemon.toml``, the folders it and the state file live in, and the voice settings."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from fish_audio_suite_daemon import DaemonConfig, load_daemon_config
from fish_audio_suite_daemon.config import (
    CONFIG_FILENAME,
    ENV_FILENAME,
    ConfigError,
    config_dir,
    env_file_path,
    env_file_problem,
    load_env_file,
    state_dir,
    voice_config,
)

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the Windows folders differ")


def _file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / CONFIG_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


def test_a_missing_file_gives_the_defaults(tmp_path: Path) -> None:
    config = load_daemon_config(tmp_path / "absent.toml")
    assert config == DaemonConfig(listen_mode="toggle", voice_id=None, idle_exit_s=0.0)


def test_the_file_sets_each_setting(tmp_path: Path) -> None:
    path = _file(tmp_path, 'listen_mode = "always-on"\nvoice_id = " abc123 "\nidle_exit_s = 900\n')
    assert load_daemon_config(path) == DaemonConfig("always-on", "abc123", 900)


def test_a_blank_voice_id_means_none(tmp_path: Path) -> None:
    assert load_daemon_config(_file(tmp_path, 'voice_id = ""')).voice_id is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('listen_mode = "push"', "listen_mode must be one of toggle, always-on"),
        ("listen_mode = 3", "listen_mode must be one of"),
        ("voice_id = 7", "voice_id must be a string"),
        ("idle_exit_s = -1", "idle_exit_s must be"),
        ('idle_exit_s = "soon"', "idle_exit_s must be"),
        ("idle_exit_s = true", "idle_exit_s must be"),
        ("idle_exit_s = nan", "idle_exit_s must be"),
        ("idle_exit_s = inf", "idle_exit_s must be"),
        ("listen_modes = 1", "unknown setting listen_modes"),
        ("not = valid = toml", "cannot read"),
    ],
)
def test_a_bad_file_is_a_config_error_that_names_the_fault(
    tmp_path: Path, text: str, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_daemon_config(_file(tmp_path, text))


def test_a_file_that_is_not_utf8_is_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / CONFIG_FILENAME
    path.write_bytes(b'voice_id = "\xff"')
    with pytest.raises(ConfigError, match="cannot read"):
        load_daemon_config(path)


def test_an_unreadable_path_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_daemon_config(tmp_path)  # a folder


def test_the_default_file_is_daemon_toml_in_the_config_folder(tmp_path: Path) -> None:
    folder = tmp_path / "cfg" / "fish-voice"
    folder.mkdir(parents=True)
    (folder / CONFIG_FILENAME).write_text('listen_mode = "always-on"')
    env = {"XDG_CONFIG_HOME": str(tmp_path / "cfg")}
    assert load_daemon_config(env=env).listen_mode == "always-on"


@posix_only
def test_the_state_folder_prefers_the_runtime_dir() -> None:
    env = {"XDG_RUNTIME_DIR": "/run/user/1000", "XDG_STATE_HOME": "/s", "HOME": "/h"}
    assert state_dir(env) == Path("/run/user/1000/fish-voice")


@posix_only
def test_the_state_folder_falls_back_to_the_state_home_then_home() -> None:
    assert state_dir({"XDG_STATE_HOME": "/s", "HOME": "/h"}) == Path("/s/fish-voice")
    assert state_dir({"HOME": "/h"}) == Path("/h/.local/state/fish-voice")
    # A relative path in an XDG variable is invalid and ignored, as the spec says.
    assert state_dir({"XDG_RUNTIME_DIR": "run", "HOME": "/h"}) == Path("/h/.local/state/fish-voice")


@posix_only
def test_the_config_folder_follows_xdg() -> None:
    assert config_dir({"XDG_CONFIG_HOME": "/c", "HOME": "/h"}) == Path("/c/fish-voice")
    assert config_dir({"HOME": "/h"}) == Path("/h/.config/fish-voice")


def test_the_folders_read_the_process_environment_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "c"))
    monkeypatch.delenv("APPDATA", raising=False)  # which Windows would read first
    assert state_dir() == tmp_path / "fish-voice"
    assert config_dir() == tmp_path / "c" / "fish-voice"


def test_windows_reads_appdata_and_localappdata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    # Absolute on the host too: a bare "/run" has no drive, so real Windows ignores it.
    roaming, local, run, home = (tmp_path / name for name in ("roaming", "local", "run", "h"))
    env = {"APPDATA": str(roaming), "LOCALAPPDATA": str(local), "HOME": str(home)}
    assert config_dir(env) == roaming / "fish-voice"
    assert state_dir(env) == local / "fish-voice"
    # XDG_RUNTIME_DIR still wins for the state folder, and a missing APPDATA falls back.
    assert state_dir({**env, "XDG_RUNTIME_DIR": str(run)}) == run / "fish-voice"
    assert config_dir({"HOME": str(home)}) == home / ".config" / "fish-voice"


def test_the_environment_voice_wins_over_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FISH_API_KEY", "key")
    monkeypatch.setenv("FISH_VOICE_ID", "from-env")
    config = voice_config(DaemonConfig(voice_id="from-file"))
    assert (config.fish_api_key, config.fish_voice_id) == ("key", "from-env")


def test_the_file_voice_fills_in_when_the_environment_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FISH_API_KEY", "key")
    monkeypatch.delenv("FISH_VOICE_ID", raising=False)
    assert voice_config(DaemonConfig(voice_id="from-file")).fish_voice_id == "from-file"
    assert voice_config(DaemonConfig()).fish_voice_id == ""


def test_the_daemon_trips_barge_in_harder_than_fish_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FISH_VOICE_VAD", raising=False)
    monkeypatch.delenv("FISH_VOICE_BARGE_RMS", raising=False)
    config = voice_config(DaemonConfig())
    assert (config.listen.vad_aggressiveness, config.barge.min_rms) == (2, 800.0)
    monkeypatch.setenv("FISH_VOICE_VAD", " ")  # blank counts as unset
    monkeypatch.setenv("FISH_VOICE_BARGE_RMS", "")
    config = voice_config(DaemonConfig())
    assert (config.listen.vad_aggressiveness, config.barge.min_rms) == (2, 800.0)


def test_the_environment_still_sets_the_vad_and_barge_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FISH_VOICE_VAD", "1")
    monkeypatch.setenv("FISH_VOICE_BARGE_RMS", "300")
    config = voice_config(DaemonConfig())
    assert (config.listen.vad_aggressiveness, config.barge.min_rms) == (1, 300.0)


# -- the env file -----------------------------------------------------------------------------

posix_files = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")


def test_env_file_in_the_config_is_a_path_relative_to_the_file(tmp_path: Path) -> None:
    path = _file(tmp_path, 'env_file = "keys.env"')
    assert load_daemon_config(path).env_file == tmp_path / "keys.env"
    # An absolute path on the host: on Windows "/etc/fish.env" has no drive, so it is relative.
    elsewhere = tmp_path / "elsewhere" / "fish.env"
    path = _file(tmp_path, f'env_file = "{elsewhere.as_posix()}"')
    assert load_daemon_config(path).env_file == elsewhere


def test_env_file_may_start_with_the_home_folder(tmp_path: Path) -> None:
    path = _file(tmp_path, 'env_file = "~/keys.env"')
    config = load_daemon_config(path, {"HOME": str(tmp_path / "home")})
    assert config.env_file == tmp_path / "home" / "keys.env"


@pytest.mark.parametrize("text", ["env_file = 3", 'env_file = ""'])
def test_a_bad_env_file_setting_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError, match="env_file must be a path"):
        load_daemon_config(_file(tmp_path, text))


def _private(path: Path, text: str = "", mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


def test_the_default_env_file_is_daemon_env_beside_daemon_toml_when_it_exists(
    tmp_path: Path,
) -> None:
    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    assert env_file_path(DaemonConfig(), env) is None
    _private(tmp_path / "fish-voice" / ENV_FILENAME)
    assert env_file_path(DaemonConfig(), env) == tmp_path / "fish-voice" / ENV_FILENAME
    named = DaemonConfig(env_file=tmp_path / "other.env")
    assert env_file_path(named, env) == tmp_path / "other.env"


@posix_files
def test_the_env_file_loads_only_fish_values_and_never_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _private(
        tmp_path / "d.env",
        "FISH_API_KEY=from-file\nFISH_VOICE_ID=from-file\nPATH=/evil\nOTHER=1\n",
    )
    for name in ("FISH_API_KEY", "OTHER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FISH_VOICE_ID", "already-set")
    before_path = os.environ["PATH"]
    assert load_env_file(DaemonConfig(env_file=path)) == path
    assert os.environ["FISH_API_KEY"] == "from-file"
    assert os.environ["FISH_VOICE_ID"] == "already-set"
    assert os.environ["PATH"] == before_path
    assert "OTHER" not in os.environ


@posix_files
def test_voice_config_reads_the_key_from_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _private(tmp_path / "d.env", "FISH_API_KEY=key-from-file\n")
    monkeypatch.delenv("FISH_API_KEY", raising=False)
    assert voice_config(DaemonConfig(env_file=path)).fish_api_key == "key-from-file"


@posix_files
@pytest.mark.parametrize("mode", [0o640, 0o604, 0o644, 0o660])
def test_an_env_file_others_can_read_is_refused(tmp_path: Path, mode: int) -> None:
    path = _private(tmp_path / "d.env", "FISH_API_KEY=k\n", mode)
    assert env_file_problem(path) is not None
    with pytest.raises(ConfigError, match="can be read by other users"):
        load_env_file(DaemonConfig(env_file=path))


def test_a_missing_or_non_file_env_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_env_file(DaemonConfig(env_file=tmp_path / "absent.env"))
    assert "not a file" in str(env_file_problem(tmp_path))


@posix_files
def test_an_env_file_that_is_not_text_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "d.env"
    path.write_bytes(b"\xff\xfe\x00")
    path.chmod(0o600)
    with pytest.raises(ConfigError, match="as text"):
        load_env_file(DaemonConfig(env_file=path))


@posix_files
def test_a_file_of_another_user_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _private(tmp_path / "d.env")
    monkeypatch.setattr(os, "getuid", lambda: path.stat().st_uid + 1)
    assert "owned by another user" in str(env_file_problem(path))


def test_no_env_file_loads_nothing(tmp_path: Path) -> None:
    assert load_env_file(DaemonConfig(), {"XDG_CONFIG_HOME": str(tmp_path)}) is None


@posix_files
def test_the_env_file_is_checked_on_the_open_file_not_on_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A file swapped in after a check by name is what gets read, so the check must be on it.
    path = _private(tmp_path / "d.env", "FISH_API_KEY=k\n")
    swapped = _private(tmp_path / "open.env", "FISH_API_KEY=other\n", 0o644)
    real_open = os.open

    def swap_then_open(name: Any, flags: int, *args: Any) -> int:
        if Path(name) == path:
            path.unlink()
            path.symlink_to(swapped)
        return real_open(name, flags, *args)

    monkeypatch.setattr(os, "open", swap_then_open)
    monkeypatch.delenv("FISH_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="can be read by other users"):
        load_env_file(DaemonConfig(env_file=path))
    assert "FISH_API_KEY" not in os.environ


@posix_files
def test_a_fifo_as_the_env_file_is_refused_without_blocking(tmp_path: Path) -> None:
    path = tmp_path / "d.env"
    os.mkfifo(path, 0o600)
    with pytest.raises(ConfigError, match="not a file"):
        load_env_file(DaemonConfig(env_file=path))


@posix_files
def test_a_symlink_to_a_private_file_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _private(tmp_path / "secrets" / "fish.env", "FISH_API_KEY=linked\n")
    link = tmp_path / "d.env"
    link.symlink_to(target)
    monkeypatch.delenv("FISH_API_KEY", raising=False)
    assert load_env_file(DaemonConfig(env_file=link)) == link
    assert os.environ["FISH_API_KEY"] == "linked"


@posix_files
def test_an_env_file_over_the_size_cap_is_refused(tmp_path: Path) -> None:
    path = _private(tmp_path / "d.env", "# " + "x" * (64 * 1024) + "\n")
    with pytest.raises(ConfigError, match="larger than"):
        load_env_file(DaemonConfig(env_file=path))
