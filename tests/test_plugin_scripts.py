"""The plugin's shell wrapper and its Stop hook script, run for real against stand-ins."""

from __future__ import annotations

import importlib.util
import io
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "fish-voice"
WRAPPER = PLUGIN / "scripts" / "fish-voice-daemon.sh"
MCP = PLUGIN / "scripts" / "fish-voice-mcp.sh"
START = PLUGIN / "scripts" / "fish-voice-start.sh"
SPEAK_FINAL = PLUGIN / "scripts" / "speak_final.py"

posix = pytest.mark.skipif(sys.platform == "win32", reason="the hooks run through sh")
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="nix-ld is NixOS only")


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("speak_final", SPEAK_FINAL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


speak_final = _load()


def _bin(tmp_path: Path, *names: str) -> tuple[Path, Path]:
    """A PATH folder of stand-ins that write their arguments to a log, and that log."""
    folder = tmp_path / "bin"
    folder.mkdir()
    log = tmp_path / "calls.log"
    for name in names:
        stub = folder / name
        stub.write_text(f'#!/bin/sh\necho "$@" >> {shlex.quote(str(log))}\n')
        stub.chmod(0o755)
    shell = shutil.which("sh")
    assert shell is not None
    (folder / "sh").symlink_to(shell)
    return folder, log


def _run(command: str, path: Path, stdin: str = "", **env: str) -> subprocess.CompletedProcess[str]:
    full = {"PATH": str(path), "CLAUDE_PLUGIN_ROOT": str(PLUGIN), **env}
    return subprocess.run(  # noqa: S603 - a shell and a command line written by this file
        ["sh", "-c", command],  # noqa: S607
        env=full,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


# -- the wrapper -----------------------------------------------------------------------------


@posix
def test_the_wrapper_runs_the_pinned_release_through_uvx(tmp_path: Path) -> None:
    folder, log = _bin(tmp_path, "uvx")
    done = _run(f"sh {shlex.quote(str(WRAPPER))} play done", folder)
    assert done.returncode == 0
    args = log.read_text()
    assert (
        "--from fish-audio-suite-daemon[mcp] @ git+https://github.com/kzndotsh/fish-audio-suite@v"
        in args
    )
    assert args.count("--with") == 2
    assert args.strip().endswith("fish-voice-daemon play done")


@posix
def test_a_source_checkout_runs_through_uv_instead(tmp_path: Path) -> None:
    folder, log = _bin(tmp_path, "uv", "uvx")
    done = _run(f"sh {shlex.quote(str(WRAPPER))} hush", folder, FISH_VOICE_SOURCE="/work/suite")
    assert done.returncode == 0
    assert log.read_text().strip() == (
        "run --quiet --project /work/suite --package fish-audio-suite-daemon --extra mcp "
        "fish-voice-daemon hush"
    )


@linux
def test_on_nixos_the_wrapper_points_at_portaudio_only(tmp_path: Path) -> None:
    folder, log = _bin(tmp_path, "uvx")
    (folder / "uvx").write_text(
        f'#!/bin/sh\necho "$LD_LIBRARY_PATH $_FISH_VOICE_PORTAUDIO_DIR" >> {shlex.quote(str(log))}\n'
    )
    readlink = shutil.which("readlink")
    assert readlink is not None
    (folder / "readlink").symlink_to(readlink)
    store = tmp_path / "store" / "portaudio" / "lib"
    store.mkdir(parents=True)
    (store / "libportaudio.so.2").write_text("")
    nix_ld = tmp_path / "nix-ld"
    nix_ld.mkdir()
    (nix_ld / "libportaudio.so.2").symlink_to(store / "libportaudio.so.2")
    (nix_ld / "libunrelated.so").write_text("")
    done = _run(
        f"sh {shlex.quote(str(WRAPPER))} doctor",
        folder,
        NIX_LD_LIBRARY_PATH=f"/nowhere:{nix_ld}",
        LD_LIBRARY_PATH="/kept",
    )
    assert done.returncode == 0
    # PortAudio's own folder, never nix-ld's, which would hand Nix binaries foreign libraries.
    # The service unit gets the same folder, since it runs Python without this wrapper.
    assert log.read_text().strip() == f"{store.resolve()}:/kept {store.resolve()}"


@posix
def test_off_nixos_the_wrapper_leaves_the_library_path_alone(tmp_path: Path) -> None:
    folder, log = _bin(tmp_path, "uvx")
    (folder / "uvx").write_text(
        f'#!/bin/sh\necho "[${{LD_LIBRARY_PATH:-}}]" >> {shlex.quote(str(log))}\n'
    )
    done = _run(f"sh {shlex.quote(str(WRAPPER))} doctor", folder)
    assert done.returncode == 0
    assert log.read_text().strip() == "[]"


@posix
def test_the_mcp_server_runs_the_pinned_release_through_uvx(tmp_path: Path) -> None:
    folder, log = _bin(tmp_path, "uvx")
    done = _run(f"sh {shlex.quote(str(MCP))}", folder)
    assert done.returncode == 0
    args = log.read_text()
    assert (
        "fish-audio-suite-daemon[mcp] @ git+https://github.com/kzndotsh/fish-audio-suite@v" in args
    )
    assert args.strip().endswith("fish-voice-mcp")


@posix
def test_the_mcp_server_runs_a_source_checkout_through_uv(tmp_path: Path) -> None:
    folder, log = _bin(tmp_path, "uv", "uvx")
    done = _run(f"sh {shlex.quote(str(MCP))}", folder, FISH_VOICE_SOURCE="/work/suite")
    assert done.returncode == 0
    assert log.read_text().strip() == (
        "run --quiet --project /work/suite --package fish-audio-suite-daemon --extra mcp "
        "fish-voice-mcp"
    )


def _env_logging_uvx(tmp_path: Path) -> tuple[Path, Path]:
    folder, log = _bin(tmp_path)
    names = "FISH_API_KEY FISH_VOICE_ID FISH_VOICE_PLUGIN_API_KEY _FISH_VOICE_ENTRY"
    lines = "".join(
        f'echo "{n}=${{{n}-unset}}" >> {shlex.quote(str(log))}\n' for n in names.split()
    )
    (folder / "uvx").write_text(f"#!/bin/sh\n{lines}")
    (folder / "uvx").chmod(0o755)
    return folder, log


@posix
def test_a_blank_plugin_setting_keeps_the_key_and_voice_from_the_environment(
    tmp_path: Path,
) -> None:
    folder, log = _env_logging_uvx(tmp_path)
    plugin = {"FISH_VOICE_PLUGIN_API_KEY": "", "FISH_VOICE_PLUGIN_VOICE_ID": ""}
    shell = {"FISH_API_KEY": "from-shell", "FISH_VOICE_ID": "voice-shell"}
    done = _run(f"sh {shlex.quote(str(MCP))}", folder, **plugin, **shell)
    assert done.returncode == 0
    assert log.read_text().split() == [
        "FISH_API_KEY=from-shell",
        "FISH_VOICE_ID=voice-shell",
        "FISH_VOICE_PLUGIN_API_KEY=unset",
        "_FISH_VOICE_ENTRY=unset",
    ]


@posix
def test_a_plugin_setting_that_is_set_wins_over_the_environment(tmp_path: Path) -> None:
    folder, log = _env_logging_uvx(tmp_path)
    plugin = {"FISH_VOICE_PLUGIN_API_KEY": "from-plugin", "FISH_VOICE_PLUGIN_VOICE_ID": "voice-p"}
    done = _run(f"sh {shlex.quote(str(MCP))}", folder, FISH_API_KEY="from-shell", **plugin)
    assert done.returncode == 0
    assert log.read_text().split()[:2] == ["FISH_API_KEY=from-plugin", "FISH_VOICE_ID=voice-p"]


@posix
def test_the_session_start_hook_starts_the_daemon_with_the_plugin_settings(
    tmp_path: Path,
) -> None:
    folder, log = _bin(tmp_path, "uvx")
    settings = {"CLAUDE_PLUGIN_OPTION_LISTEN_MODE": "always-on"}
    done = _run(f"sh {shlex.quote(str(START))}", folder, **settings)
    assert done.returncode == 0
    assert log.read_text().strip().endswith("fish-voice-daemon start --listen-mode always-on")


@posix
@pytest.mark.parametrize("mode", ["", "sideways"])
def test_the_session_start_hook_leaves_an_unknown_mode_to_the_daemon(
    tmp_path: Path, mode: str
) -> None:
    folder, log = _bin(tmp_path, "uvx")
    done = _run(f"sh {shlex.quote(str(START))}", folder, CLAUDE_PLUGIN_OPTION_LISTEN_MODE=mode)
    assert done.returncode == 0
    assert log.read_text().strip().endswith("fish-voice-daemon start")


@posix
def test_the_session_start_hook_maps_the_key_and_voice_only_when_set(tmp_path: Path) -> None:
    folder, log = _env_logging_uvx(tmp_path)
    blank = {"CLAUDE_PLUGIN_OPTION_FISH_API_KEY": "", "CLAUDE_PLUGIN_OPTION_VOICE_ID": ""}
    _run(f"sh {shlex.quote(str(START))}", folder, FISH_API_KEY="from-shell", **blank)
    assert log.read_text().split()[:2] == ["FISH_API_KEY=from-shell", "FISH_VOICE_ID=unset"]
    log.unlink()
    set_ = {
        "CLAUDE_PLUGIN_OPTION_FISH_API_KEY": "from-plugin",
        "CLAUDE_PLUGIN_OPTION_VOICE_ID": "v",
    }
    _run(f"sh {shlex.quote(str(START))}", folder, FISH_API_KEY="from-shell", **set_)
    assert log.read_text().split()[:2] == ["FISH_API_KEY=from-plugin", "FISH_VOICE_ID=v"]


@posix
@pytest.mark.parametrize("verb", ["play done", "hush", "fish-voice-start.sh"])
def test_every_hook_command_exits_0_and_prints_nothing_even_with_no_uvx(
    tmp_path: Path, verb: str
) -> None:
    folder, _ = _bin(tmp_path)  # only sh: there is no uvx at all
    hooks = json.loads((PLUGIN / "hooks" / "hooks.json").read_text())["hooks"]
    commands = [
        h["command"]
        for groups in hooks.values()
        for g in groups
        for h in g["hooks"]
        if verb in h["command"]
    ]
    assert commands
    for command in commands:
        done = _run(command, folder)
        assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


def _interrupt_command() -> str:
    hooks = json.loads((PLUGIN / "hooks" / "hooks.json").read_text())["hooks"]
    return str(hooks["Interrupt"][0]["hooks"][0]["command"])


@posix
def test_the_interrupt_hook_hands_its_input_to_hush_to_read_the_session(tmp_path: Path) -> None:
    # The daemon's CLI parses the hook's JSON (hush --hook-stdin), not sed: the wrapper must
    # pass stdin through to it untouched.
    folder, log = _bin(tmp_path)
    stub = folder / "uvx"
    stub.write_text(
        f'#!/bin/sh\necho "$@" >> {shlex.quote(str(log))}\ncat >> {shlex.quote(str(log))}\n'
    )
    stub.chmod(0o755)
    cat = shutil.which("cat")
    assert cat is not None
    (folder / "cat").symlink_to(cat)
    event = json.dumps({"hook_event_name": "Interrupt", "session_id": "abc-123", "cwd": "/w"})
    done = _run(_interrupt_command(), folder, event)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    first, rest = log.read_text().split("\n", 1)
    assert first.endswith("fish-voice-daemon hush --hook-stdin")
    assert json.loads(rest)["session_id"] == "abc-123"


def _monitor_command() -> str:
    entries = json.loads((PLUGIN / "monitors" / "monitors.example.json").read_text())
    return str(entries[0]["command"])


@posix
def test_the_tail_monitor_follows_this_session_and_skips_one_with_a_mod(tmp_path: Path) -> None:
    folder, log = _bin(tmp_path, "uvx")
    env = shutil.which("env")
    assert env is not None
    (folder / "env").symlink_to(env)
    done = _run(_monitor_command(), folder, CLAUDE_CODE_SESSION_ID="abc-123")
    assert done.returncode == 0
    assert log.read_text().strip().endswith("fish-voice-daemon tail --session abc-123 --unless-mod")


@posix
def test_the_tail_monitor_prints_nothing_and_succeeds_without_a_session_id(tmp_path: Path) -> None:
    folder, log = _bin(tmp_path, "uvx")
    done = _run(_monitor_command(), folder)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert not log.exists()  # it never started a tail, so it cannot show another session's words


@posix
def test_a_failing_uvx_does_not_fail_the_hook(tmp_path: Path) -> None:
    folder, _ = _bin(tmp_path)
    (folder / "uvx").write_text("#!/bin/sh\necho boom >&2\nexit 7\n")
    (folder / "uvx").chmod(0o755)
    command = json.loads((PLUGIN / "hooks" / "hooks.json").read_text())["hooks"]["Stop"][0][
        "hooks"
    ][0]["command"]
    done = _run(command, folder)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


# -- speaking the final answer ---------------------------------------------------------------


def test_prose_is_read_as_written() -> None:
    assert speak_final.speakable("All tests pass. Nothing else changed.") == (
        "All tests pass. Nothing else changed."
    )


def test_names_keep_their_underscores_and_emphasis_goes() -> None:
    spoken = speak_final.speakable("Set FISH_API_KEY, then _really_ check **speak_stream**.")
    assert spoken == "Set FISH_API_KEY, then really check speak_stream."


def test_a_home_path_keeps_its_tilde_and_inline_tildes_are_no_fence() -> None:
    assert speak_final.speakable("Look in ~/src/app.py, ~~not here~~.") == (
        "Look in ~/src/app.py, not here."
    )
    assert speak_final.speakable("Use `~~~` then run the tests.") == "Use `` then run the tests."


def test_code_tables_and_links_are_not_read_out() -> None:
    message = (
        "## Done\n"
        "- I fixed the loop in `main.py`.\n"
        "```python\nprint('hi')\n```\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n"
        "See [the docs](https://example.com/docs) or https://example.com/x for more."
    )
    spoken = speak_final.speakable(message)
    assert "print" not in spoken
    assert "|" not in spoken
    assert "https" not in spoken
    # Inline code keeps its backticks for the daemon, which says it as words and drops them.
    assert spoken.startswith("Done I fixed the loop in `main.py`.")
    assert "the docs" in spoken
    assert "a link" in spoken
    assert spoken.endswith(speak_final.ON_SCREEN)


def test_an_unclosed_code_fence_is_still_dropped() -> None:
    assert speak_final.speakable("Here:\n```py\nx = 1") == f"Here: {speak_final.ON_SCREEN}"


def test_a_long_answer_is_cut_at_a_sentence_and_points_to_the_screen() -> None:
    sentence = "This sentence has some words in it. "
    spoken = speak_final.speakable(sentence * 40)
    assert spoken.endswith(f"in it. {speak_final.ON_SCREEN}")
    assert len(spoken) <= speak_final.MAX_CHARS + len(speak_final.ON_SCREEN) + 1


def test_a_long_answer_with_no_sentence_end_is_cut_at_a_word() -> None:
    spoken = speak_final.speakable("word " * 400)
    assert spoken.endswith(f"word {speak_final.ON_SCREEN}")
    assert len(spoken) < speak_final.MAX_CHARS + 40


def test_an_answer_of_only_code_is_not_spoken() -> None:
    assert speak_final.speakable("```\nonly code\n```") == ""


def _main(
    monkeypatch: pytest.MonkeyPatch, stdin: str, *, mode: str | None, runner: Path | None
) -> int:
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    if mode is None:
        monkeypatch.delenv("CLAUDE_PLUGIN_OPTION_SPEAK_MODE", raising=False)
    else:
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_SPEAK_MODE", mode)
    if runner is None:
        monkeypatch.delenv("FISH_VOICE_DAEMON_SH", raising=False)
    else:
        monkeypatch.setenv("FISH_VOICE_DAEMON_SH", str(runner))
    return speak_final.main()


@posix
def test_the_hook_says_the_last_message_when_the_mode_is_final(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log = tmp_path / "say.log"
    runner = tmp_path / "runner.sh"
    runner.write_text(f'#!/bin/sh\nprintf "%s|" "$@" >> {shlex.quote(str(log))}\n')
    event = json.dumps(
        {"hook_event_name": "Stop", "session_id": "s1", "last_assistant_message": "-v is on."}
    )
    assert _main(monkeypatch, event, mode="final", runner=runner) == 0
    # The session lets the daemon skip a turn in which it already spoke.
    assert log.read_text() == "say|--final|--session|s1|--|-v is on.|"
    log.unlink()
    event = json.dumps({"last_assistant_message": "All green.", "session_id": 7})
    assert _main(monkeypatch, event, mode="final", runner=runner) == 0
    assert log.read_text() == "say|--final|--|All green.|"


@pytest.mark.parametrize("mode", [None, "all", "off"])
def test_the_hook_stays_quiet_in_the_other_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str | None
) -> None:
    marker = tmp_path / "ran"
    runner = tmp_path / "runner.sh"
    runner.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\n")
    event = json.dumps({"last_assistant_message": "All green."})
    assert _main(monkeypatch, event, mode=mode, runner=runner) == 0
    assert not marker.exists()


@pytest.mark.parametrize(
    "stdin", ["", "not json", "[]", "{}", json.dumps({"last_assistant_message": None})]
)
def test_the_hook_exits_0_on_any_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stdin: str
) -> None:
    assert _main(monkeypatch, stdin, mode="final", runner=tmp_path / "missing.sh") == 0


@posix
def test_the_hook_exits_0_when_the_daemon_command_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = json.dumps({"last_assistant_message": "Hello there."})
    monkeypatch.setenv("PATH", "")
    assert _main(monkeypatch, event, mode="final", runner=Path("/nonexistent/runner.sh")) == 0
