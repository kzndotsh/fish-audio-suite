"""scripts/release_prep.py sets every version a release needs and drafts its changelog."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "release_prep", ROOT / "scripts" / "release_prep.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("0.2.0", ">=0.2,<0.3"),
        ("0.2.5", ">=0.2,<0.3"),
        ("1.0.0", ">=1.0,<2"),
        ("2.3.1", ">=2.3,<3"),
    ],
)
def test_the_kit_range_follows_what_may_break(version: str, expected: str) -> None:
    assert _script().kit_range(version) == expected


@pytest.mark.parametrize("name", ["proxy", "voice", "daemon"])
def test_a_package_gets_the_new_version_and_kit_range(name: str) -> None:
    text = (ROOT / "packages" / name / "pyproject.toml").read_text()
    project = tomllib.loads(_script().set_project_version(text, "0.2.0"))["project"]
    assert project["version"] == "0.2.0"
    kit = [dep for dep in project["dependencies"] if dep.startswith("fish-audio-suite-kit")]
    assert kit == ["fish-audio-suite-kit>=0.2,<0.3"]


def test_the_daemon_gets_the_new_voice_range_with_its_extras() -> None:
    text = (ROOT / "packages" / "daemon" / "pyproject.toml").read_text()
    project = tomllib.loads(_script().set_project_version(text, "0.3.0"))["project"]
    assert "fish-audio-suite-voice[speakers,vad,aec]>=0.3,<0.4" in project["dependencies"]
    assert "fish-audio-suite-kit>=0.3,<0.4" in project["dependencies"]


def test_kit_keeps_its_own_name_and_gets_the_new_version() -> None:
    text = (ROOT / "packages" / "kit" / "pyproject.toml").read_text()
    project = tomllib.loads(_script().set_project_version(text, "0.2.0"))["project"]
    assert project["name"] == "fish-audio-suite-kit"
    assert project["version"] == "0.2.0"


def test_the_installer_gets_the_new_version_and_pins_that_voice() -> None:
    text = (ROOT / "packaging" / "briefcase" / "pyproject.toml").read_text()
    briefcase = tomllib.loads(_script().set_briefcase_version(text, "0.2.0"))["tool"]["briefcase"]
    assert briefcase["version"] == "0.2.0"
    assert briefcase["app"]["fish-voice"]["requires"] == ["fish-audio-suite-voice[cli,tui]==0.2.0"]


def test_the_plugin_gets_the_new_version_and_ref() -> None:
    script = _script()
    manifest = (ROOT / "plugins" / "fish-voice" / ".claude-plugin" / "plugin.json").read_text()
    assert json.loads(script.set_plugin_version(manifest, "0.3.0"))["version"] == "0.3.0"
    mcp = (ROOT / "plugins" / "fish-voice" / ".mcp.json").read_text()
    refs = script.set_plugin_ref(mcp, "0.3.0")
    args = json.loads(refs)["mcpServers"]["voice"]["args"]
    specs = [a for a in args if "git+" in a]
    assert len(specs) == 3
    assert all("@v0.3.0#subdirectory=packages/" in a for a in specs)
    assert "v0.2.0" not in refs
    wrapper = (ROOT / "plugins" / "fish-voice" / "scripts" / "fish-voice-daemon.sh").read_text()
    moved = script.set_plugin_ref(wrapper, "0.3.0")
    assert "\nREF=v0.3.0\n" in moved
    assert moved.count("v0.") == 1


def test_the_changelog_keeps_what_users_see_and_calls_out_breaking_changes() -> None:
    section = _script().changelog_section(
        "0.2.0",
        [
            "feat(voice): duck a reply while Fish judges speech over it",
            "fix(voice)!: rename FISH_VOICE_X to FISH_VOICE_Y",
            "fix: read a Windows prompt file with plain newlines",
            "perf(llm): keep the connection warm",
            "docs: say drafts skip CI",
            "ci: run the tests in parallel",
            "Merge pull request #1 from somewhere",
        ],
    )
    assert section.startswith("## 0.2.0 (pre-release)\n")
    assert "### Breaking changes\n\n- voice: rename FISH_VOICE_X to FISH_VOICE_Y" in section
    assert "### Added\n\n- voice: duck a reply while Fish judges speech over it" in section
    assert "### Fixed\n\n- read a Windows prompt file with plain newlines" in section
    assert "### Changed\n\n- llm: keep the connection warm" in section
    for left_out in ("drafts skip CI", "in parallel", "Merge pull request"):
        assert left_out not in section


def test_a_stable_release_has_no_pre_release_mark() -> None:
    assert _script().changelog_section("1.0.0", []).startswith("## 1.0.0\n")


def test_a_bad_version_is_refused() -> None:
    with pytest.raises(ValueError, match=r"X\.Y\.Z"):
        _script().parse_version("1.0")


def test_a_failed_relock_puts_every_file_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = _script()
    copies: list[Path] = []
    sources = [*script.PACKAGES, script.BRIEFCASE, script.ROOT / "uv.lock", script.CHANGELOG]
    for source in [*sources, script.PLUGIN_MANIFEST, *script.PLUGIN_REFS]:
        target = tmp_path / source.relative_to(script.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
        copies.append(target)
    # Windows line endings in one file: the rollback must give back the same bytes.
    copies[6].write_bytes(copies[6].read_bytes().replace(b"\n", b"\r\n"))
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script, "PACKAGES", copies[:4])
    monkeypatch.setattr(script, "BRIEFCASE", copies[4])
    monkeypatch.setattr(script, "CHANGELOG", copies[6])
    # The plugin's files too, so the real ones are never touched while other tests read them.
    monkeypatch.setattr(script, "PLUGIN_MANIFEST", copies[7])
    monkeypatch.setattr(script, "PLUGIN_REFS", copies[8:])
    originals = {path: path.read_bytes() for path in copies}

    def failing_lock(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(2, ["uv", "lock"])

    monkeypatch.setattr(script.subprocess, "run", failing_lock)
    # One minor version past the repository's own, so the test holds after every release.
    major, minor, _ = script.parse_version(
        tomllib.loads(copies[0].read_text())["project"]["version"]
    )
    monkeypatch.setattr(sys, "argv", ["release_prep.py", f"{major}.{minor + 1}.0"])
    with pytest.raises(subprocess.CalledProcessError):
        script.main()
    assert {path: path.read_bytes() for path in copies} == originals
