"""``daemon.toml``, the folders it and the state file live in, and the voice settings."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from fish_audio_suite_daemon import DaemonConfig, load_daemon_config
from fish_audio_suite_daemon.config import (
    CONFIG_FILENAME,
    ConfigError,
    config_dir,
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
