"""The Claude Code plugin in plugins/fish-voice and the marketplace that lists it.

Each test names the rule and the file to fix. When the ``claude`` CLI is installed, the last
tests also run its own validator over the plugin and the marketplace.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from fish_audio_suite_daemon.cli import _parser  # pyright: ignore[reportPrivateUsage]
from fish_audio_suite_daemon.earcons import EARCONS
from fish_audio_suite_daemon.mcp_server import (
    LISTEN_MODE_ENV,
    SPEAK_MODE_ENV,
    SPEAK_MODES,
)
from fish_audio_suite_daemon.protocol import LISTEN_MODES

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "fish-voice"
MANIFEST = PLUGIN / ".claude-plugin" / "plugin.json"
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
REPO_URL = "https://github.com/kzndotsh/fish-audio-suite"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _plugin_text() -> str:
    """Everything the plugin ships that Claude Code or a shell reads, as one string."""
    files = [p for p in PLUGIN.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return "\n".join(p.read_text(encoding="utf-8") for p in files if p.name != "plugin.json")


def _commands() -> list[tuple[str, dict[str, Any]]]:
    hooks = _json(PLUGIN / "hooks" / "hooks.json")["hooks"]
    return [
        (event, hook)
        for event, groups in hooks.items()
        for group in groups
        for hook in group["hooks"]
    ]


# -- the manifest ----------------------------------------------------------------------------


def test_the_manifest_names_the_plugin_and_matches_the_repository() -> None:
    """Fix ``plugin.json``: the metadata must agree with the repo's own."""
    manifest = _json(MANIFEST)
    daemon = tomllib.loads((ROOT / "packages" / "daemon" / "pyproject.toml").read_text())
    assert manifest["name"] == "fish-voice"
    assert manifest["version"] == daemon["project"]["version"], "run just release-prep"
    assert manifest["description"]
    assert manifest["author"]["name"] == "Logan Honeycutt"
    assert manifest["repository"] == REPO_URL
    assert manifest["license"] == daemon["project"]["license"] == "MIT"
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")


def test_every_option_is_read_by_something_and_every_reference_is_declared() -> None:
    """Fix ``plugin.json`` userConfig: an option nothing reads is dead, a read of none fails."""
    options = _json(MANIFEST)["userConfig"]
    text = _plugin_text()
    mod = (PLUGIN / "hooks" / "hands-free.js").read_text()
    for key in options:
        used = (
            f"${{user_config.{key}}}" in text
            or f"CLAUDE_PLUGIN_OPTION_{key.upper()}" in text
            or f"options.{key}" in mod  # the hands-free mod reads its options from register()
        )
        assert used, f"userConfig.{key} is declared and nothing in the plugin reads it"
    for referenced in re.findall(r"\$\{user_config\.(\w+)\}", text):
        assert referenced in options, f"{referenced} is read but not declared in userConfig"


def test_the_fixed_choices_are_the_ones_the_code_accepts() -> None:
    """Fix ``plugin.json`` userConfig options to match the daemon and the MCP server."""
    options = _json(MANIFEST)["userConfig"]
    assert options["listen_mode"]["options"] == list(LISTEN_MODES)
    assert options["speak_mode"]["options"] == list(SPEAK_MODES)
    for key in ("listen_mode", "speak_mode"):
        assert options[key]["default"] in options[key]["options"]
    assert options["listen_mode"]["default"] == "toggle"
    assert options["fish_api_key"]["sensitive"] is True


def test_the_mcp_server_gets_the_settings_under_the_names_it_reads() -> None:
    """Fix ``.mcp.json`` env: the names must be the ones the daemon and the server read."""
    server = _json(PLUGIN / ".mcp.json")["mcpServers"]["voice"]
    # The key and voice go under FISH_VOICE_PLUGIN_* names: fish-voice-mcp.sh moves each one to
    # FISH_API_KEY or FISH_VOICE_ID only when it is set, so a blank setting hides nothing.
    assert server["env"] == {
        "FISH_VOICE_PLUGIN_API_KEY": "${user_config.fish_api_key}",
        "FISH_VOICE_PLUGIN_VOICE_ID": "${user_config.voice_id}",
        LISTEN_MODE_ENV: "${user_config.listen_mode}",
        SPEAK_MODE_ENV: "${user_config.speak_mode}",
    }
    assert server["command"] == "sh"
    assert server["args"] == ["${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-mcp.sh"]


def test_the_hands_free_mod_is_registered_and_its_choices_match_the_manifest() -> None:
    """Fix ``hooks/hooks.json`` modules and the mod's constants against ``plugin.json``."""
    (module,) = _json(PLUGIN / "hooks" / "hooks.json")["modules"]
    source = (PLUGIN / "hooks" / module).read_text(encoding="utf-8")
    options = _json(MANIFEST)["userConfig"]
    for name, key in (("SPEAK_MODES", "speak_mode"), ("BARGE_IN_MODES", "barge_in")):
        match = re.search(rf"const {name} = (\[[^\]]*\])", source)
        assert match, f"{module} has no {name}"
        assert json.loads(match[1].replace("'", '"')) == options[key]["options"]
    assert options["barge_in"]["default"] == "stop-audio"
    for key in ("talk_key", "stop_key"):
        default = options[key]["default"]
        assert re.search(rf"{key.split('_')[0]}Key: '{re.escape(default)}'", source), key


def test_the_plugin_has_no_top_level_bin() -> None:
    """claude.ai and Cowork refuse a plugin with a ``bin/`` folder: keep scripts in scripts/."""
    assert not (PLUGIN / "bin").exists()


# -- the pinned release ----------------------------------------------------------------------


def test_the_wrapper_pins_the_same_release_as_the_manifest() -> None:
    """Fix the ref in ``scripts/fish-voice-daemon.sh``: ``just release-prep``."""
    version = _json(MANIFEST)["version"]
    wrapper = (PLUGIN / "scripts" / "fish-voice-daemon.sh").read_text()
    assert re.search(r"^REF=(\S+)$", wrapper, re.MULTILINE)
    assert f"REF=v{version}\n" in wrapper
    assert f"{REPO_URL}@" in wrapper
    # The MCP server runs through the wrapper, so it names no release of its own.
    assert "git+" not in (PLUGIN / ".mcp.json").read_text()
    assert "fish-voice-daemon.sh" in (PLUGIN / "scripts" / "fish-voice-mcp.sh").read_text()


def test_the_extras_the_plugin_installs_exist() -> None:
    """Fix the extras in the wrapper: ``mcp`` is the daemon's, the audio ones are voice's."""
    daemon = tomllib.loads((ROOT / "packages" / "daemon" / "pyproject.toml").read_text())
    assert "mcp" in daemon["project"]["optional-dependencies"]
    assert "fish-voice-mcp" in daemon["project"]["scripts"]
    voice = tomllib.loads((ROOT / "packages" / "voice" / "pyproject.toml").read_text())
    for extra in ("speakers", "vad", "aec"):
        assert extra in voice["project"]["optional-dependencies"]


# -- hooks -----------------------------------------------------------------------------------


def test_the_hooks_play_the_right_earcon_for_each_event() -> None:
    """Fix ``hooks/hooks.json``: which sound plays on which event."""
    played: dict[str, set[str]] = {}
    for event, hook in _commands():
        found = re.search(r"fish-voice-daemon\.sh\"? (play|hush)(?: (\w+))?", hook["command"])
        if found:
            played.setdefault(event, set()).add(found[2] or found[1])
    assert played == {
        "Notification": {"attention"},
        "PermissionRequest": {"attention"},
        "Stop": {"done"},
        "StopFailure": {"error"},
        "Interrupt": {"hush"},
    }
    assert set().union(*played.values()) - {"hush"} <= set(EARCONS)


def test_a_new_or_resumed_session_starts_the_daemon() -> None:
    """Fix ``hooks/hooks.json``: /fish and the mod need a daemon before any voice tool call.

    Each message starts it too, so a daemon stopped with /fish quit or by its idle exit comes
    back without a voice tool call: the mod cannot start a process.
    """
    starts = [(e, h) for e, h in _commands() if "fish-voice-start.sh" in h["command"]]
    assert [e for e, _ in starts] == ["SessionStart", "UserPromptSubmit"]
    (group,) = _json(PLUGIN / "hooks" / "hooks.json")["hooks"]["SessionStart"]
    assert group["matcher"] == "startup|resume"


def test_every_hook_is_quiet_never_fails_and_only_the_interrupt_waits() -> None:
    """Fix ``hooks/hooks.json``: a hook must never fail, print or hold up Claude Code."""
    for event, hook in _commands():
        command = hook["command"]
        assert hook["type"] == "command"
        assert "${user_config" not in command, "shell-form hooks reject user_config references"
        assert command.endswith(("|| true", "exit 0")), f"{event}: {command}"
        assert "UV_OFFLINE=1" in command, f"{event} must not touch the network"
        assert hook["timeout"] <= 130
        assert hook.get("async", False) is (event != "Interrupt"), event  # async is ignored there


def test_the_hooks_call_commands_and_paths_that_exist() -> None:
    """Fix ``hooks/hooks.json``: every script it runs, and every CLI command, must exist."""
    parser = _parser()
    commands = next(a for a in parser._actions if a.dest == "command")  # noqa: SLF001
    known = set(commands.choices or ())
    for _, hook in _commands():
        for path in re.findall(r"\$\{CLAUDE_PLUGIN_ROOT\}/([\w./-]+)", hook["command"]):
            assert (PLUGIN / path).is_file(), f"{path} is missing"
        verb = re.search(r"fish-voice-daemon\.sh\"? (\w+)", hook["command"])
        if verb:
            assert verb[1] in known
    for script in (PLUGIN / "scripts").glob("*.sh"):
        assert _executable(script), f"{script.name} must be executable (chmod +x)"


def _executable(script: Path) -> bool:
    if sys.platform != "win32":
        return bool(script.stat().st_mode & 0o111)
    # Windows has no execute bit, so read the mode git will check the file out with.
    git = shutil.which("git")
    assert git, "git is needed to read a script's mode on Windows"
    staged = subprocess.run(  # noqa: S603
        [git, "ls-files", "--stage", "--", str(script.relative_to(ROOT))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return staged.startswith("100755")


def test_the_setup_skill_calls_scripts_and_commands_that_exist() -> None:
    """Fix ``skills/setup/SKILL.md``: the commands it tells Claude to run."""
    text = (PLUGIN / "skills" / "setup" / "SKILL.md").read_text()
    for path in re.findall(r"\$\{CLAUDE_PLUGIN_ROOT\}/([\w./-]+)", text):
        assert (PLUGIN / path).is_file()
    for verb in re.findall(r"fish-voice-daemon\.sh\"? (\w+)", text):
        assert verb in {"doctor", "stop", "play", "status", "service"}


def test_the_tail_monitor_is_an_opt_in_example_and_not_loaded() -> None:
    """Fix ``monitors/``: a monitor runs in every session and cannot read the settings."""
    assert not (PLUGIN / "monitors" / "monitors.json").exists(), "keep it opt-in: ship the example"
    assert "experimental" not in _json(MANIFEST)
    entries = json.loads((PLUGIN / "monitors" / "monitors.example.json").read_text())
    assert [e["name"] for e in entries] == ["fish-voice-heard"]
    for entry in entries:
        assert set(entry) <= {"name", "command", "description", "when"}  # entries are strict
        assert {"name", "command", "description"} <= set(entry)
        command = entry["command"]
        assert "${user_config" not in command, "a monitor cannot reference user_config"
        assert "CLAUDE_PLUGIN_OPTION" not in command, "a monitor gets no plugin options"
        for path in re.findall(r"\$\{CLAUDE_PLUGIN_ROOT\}/([\w./-]+)", command):
            assert (PLUGIN / path).is_file(), f"{path} is missing"
        tail = next(a for a in _parser()._actions if a.dest == "command")  # noqa: SLF001
        assert "tail" in (tail.choices or ())
        assert re.search(r"fish-voice-daemon\.sh\"? tail --session \S+ --unless-mod", command)


# -- skills and the output style -------------------------------------------------------------


@pytest.mark.parametrize("path", ["skills/fish-voice/SKILL.md", "skills/setup/SKILL.md"])
def test_a_skill_has_a_name_a_description_and_a_body(path: str) -> None:
    """Fix the frontmatter of the skill: Claude picks skills by their description."""
    text = (PLUGIN / path).read_text()
    match = re.match(r"---\n(.*?)\n---\n(.+)", text, re.DOTALL)
    assert match, f"{path} needs YAML frontmatter"
    front = dict(line.split(": ", 1) for line in match[1].splitlines())
    assert front["name"] == Path(path).parent.name
    assert len(front["description"]) > 40
    assert len(match[2].strip()) > 200


def test_the_voice_output_style_keeps_the_coding_instructions() -> None:
    """Fix ``output-styles/voice.md``: it changes the tone, not what Claude does."""
    text = (PLUGIN / "output-styles" / "voice.md").read_text()
    assert "keep-coding-instructions: true" in text
    assert "name: voice" in text


# -- the marketplace -------------------------------------------------------------------------


def test_the_marketplace_lists_the_plugin_at_its_path() -> None:
    """Fix ``.claude-plugin/marketplace.json``: it must point at the plugin folder."""
    market = _json(MARKETPLACE)
    assert market["name"]
    assert market["owner"]["name"] == "Logan Honeycutt"
    (entry,) = market["plugins"]
    assert entry["name"] == _json(MANIFEST)["name"]
    assert entry["source"].startswith("./")
    assert (ROOT / entry["source"] / ".claude-plugin" / "plugin.json").is_file()
    assert "version" not in entry, "the version lives in plugin.json only"


# -- the claude CLI's own validator, when it is installed -------------------------------------


@pytest.mark.skipif(
    shutil.which("claude") is None or sys.platform == "win32", reason="needs the claude CLI"
)
@pytest.mark.parametrize("target", [PLUGIN, ROOT])
def test_claude_plugin_validate_passes(target: Path) -> None:
    """Fix what ``claude plugin validate`` reports. Skipped without the CLI."""
    claude = shutil.which("claude")
    assert claude is not None
    result = subprocess.run(  # noqa: S603 - the CLI found on PATH, arguments from this file
        [claude, "plugin", "validate", str(target)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
