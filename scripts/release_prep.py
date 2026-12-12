r"""Prepare a release: set the version everywhere and draft its changelog section.

    uv run python scripts/release_prep.py 0.2.0         # or: just release-prep 0.2.0

It sets the new version in the four packages, the Briefcase installer and the Claude Code
plugin (its manifest, and the git ref the plugin installs the daemon from), moves the kit
range that proxy, voice and the daemon depend on, and the voice range the daemon depends on, relocks, and writes a CHANGELOG.md section from the
Conventional Commits since the last `v*` tag: features, fixes, performance work and
breaking changes, with the rest left out. It commits nothing. Read and edit the section,
commit it on a branch, open the pull request, and once it is merged push the tag:

    git tag v0.2.0 && git push origin v0.2.0

The tag runs the release workflows. They check every version and the changelog section
against the tag, so a step this script missed stops the release rather than shipping.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [
    ROOT / "packages" / name / "pyproject.toml" for name in ("kit", "proxy", "voice", "daemon")
]
BRIEFCASE = ROOT / "packaging" / "briefcase" / "pyproject.toml"
PLUGIN = ROOT / "plugins" / "fish-voice"
PLUGIN_MANIFEST = PLUGIN / ".claude-plugin" / "plugin.json"
# The files that name the release the plugin installs: the MCP server config, and the wrapper
# its hooks run.
PLUGIN_REFS = [PLUGIN / ".mcp.json", PLUGIN / "scripts" / "fish-voice-daemon.sh"]
CHANGELOG = ROOT / "CHANGELOG.md"

_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_COMMIT = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]+)\))?(?P<breaking>!)?: (?P<subject>.+)$"
)
# The commit types users see, in the order the section lists them. Everything else
# (docs, tests, CI, chores, refactors, builds) stays out of the changelog.
_GROUPS = {"feat": "Added", "fix": "Fixed", "perf": "Changed"}


def parse_version(text: str) -> tuple[int, int, int]:
    """Read ``X.Y.Z``.

    Parameters
    ----------
    text : str
        The version, without a leading ``v``.

    Returns
    -------
    tuple of int
        Major, minor and patch.

    Raises
    ------
    ValueError
        When it is not three dot-separated numbers.
    """
    match = _VERSION.match(text)
    if match is None:
        raise ValueError(f"{text!r} is not X.Y.Z")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def kit_range(version: str) -> str:
    """Return the versions of a package that proxy, voice and the daemon accept.

    Parameters
    ----------
    version : str
        The version being released. Kit and voice move in step, so one range fits both.

    Returns
    -------
    str
        Before 1.0.0 a minor release may break, so ``>=0.M,<0.(M+1)``; from 1.0.0,
        ``>=X.Y,<(X+1)``.
    """
    major, minor, _ = parse_version(version)
    if major == 0:
        return f">=0.{minor},<0.{minor + 1}"
    return f">={major}.{minor},<{major + 1}"


def set_project_version(text: str, version: str) -> str:
    """Set ``version`` in a pyproject's ``[project]`` table and move its kit and voice ranges.

    Parameters
    ----------
    text : str
        A package's pyproject.toml.
    version : str
        The new version.

    Returns
    -------
    str
        The file with both changes.
    """
    text = re.sub(r'(?m)^version = "[^"]+"$', f'version = "{version}"', text, count=1)
    # Only a requirement, with its specifier: a package's own name line must stay as it is.
    # The daemon's voice requirement carries extras, which the range follows.
    return re.sub(
        r'"fish-audio-suite-(kit|voice)((?:\[[^\]]*\])?)[<>=~!][^"]*"',
        lambda m: f'"fish-audio-suite-{m[1]}{m[2]}{kit_range(version)}"',
        text,
    )


def set_briefcase_version(text: str, version: str) -> str:
    """Set the installer's version and the voice version it pins.

    Parameters
    ----------
    text : str
        packaging/briefcase/pyproject.toml.
    version : str
        The new version.

    Returns
    -------
    str
        The file with both changes.
    """
    text = re.sub(r'(?m)^version = "[^"]+"$', f'version = "{version}"', text, count=1)
    return re.sub(
        r'"fish-audio-suite-voice\[([^\]]+)\]==[^"]+"',
        rf'"fish-audio-suite-voice[\1]=={version}"',
        text,
    )


def set_plugin_version(text: str, version: str) -> str:
    """Set the plugin manifest's version.

    Parameters
    ----------
    text : str
        plugins/fish-voice/.claude-plugin/plugin.json.
    version : str
        The new version.

    Returns
    -------
    str
        The file with its ``"version"`` set.
    """
    return re.sub(r'(?m)^(\s*"version": )"[^"]+"', rf'\1"{version}"', text, count=1)


def set_plugin_ref(text: str, version: str) -> str:
    """Point the plugin at the git tag of the release it ships with.

    Parameters
    ----------
    text : str
        ``.mcp.json`` or ``scripts/fish-voice-daemon.sh`` of the plugin.
    version : str
        The new version, without the ``v``.

    Returns
    -------
    str
        The file with every ``@vX.Y.Z#`` in a git URL and the ``REF=vX.Y.Z`` line set to
        ``v{version}``.
    """
    text = re.sub(r"(?m)^REF=v\d+\.\d+\.\d+$", f"REF=v{version}", text)
    return re.sub(r"(git\+https://[^\s\"@]+)@v\d+\.\d+\.\d+#", rf"\1@v{version}#", text)


def changelog_section(version: str, subjects: list[str]) -> str:
    """Draft the changelog section for ``version`` from commit subjects.

    Parameters
    ----------
    version : str
        The new version.
    subjects : list of str
        Commit subjects since the last release, newest first.

    Returns
    -------
    str
        A ``## version`` section, marked pre-release before 1.0.0.
    """
    breaking: list[str] = []
    grouped: dict[str, list[str]] = {title: [] for title in _GROUPS.values()}
    for subject in subjects:
        match = _COMMIT.match(subject)
        if match is None:
            continue
        line = match["subject"]
        if match["scope"]:
            line = f"{match['scope']}: {line}"
        if match["breaking"]:
            breaking.append(line)
        elif match["type"] in _GROUPS:
            grouped[_GROUPS[match["type"]]].append(line)
    major, _, _ = parse_version(version)
    heading = f"## {version} (pre-release)" if major == 0 else f"## {version}"
    parts = [heading]
    for title, lines in [("Breaking changes", breaking), *grouped.items()]:
        if lines:
            parts.append(f"### {title}\n\n" + "\n".join(f"- {line}" for line in lines))
    if len(parts) == 1:
        parts.append("- No user-facing changes.")
    return "\n\n".join(parts) + "\n"


def _git(*args: str) -> str:
    # git from PATH, with arguments this script writes: nothing comes from outside.
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _subjects_since_last_tag() -> list[str]:
    tags = _git("tag", "--list", "v*", "--sort=-v:refname").split()
    revisions = f"{tags[0]}..HEAD" if tags else "HEAD"
    return _git("log", "--no-merges", "--format=%s", revisions).splitlines()


def main() -> int:
    """Update the files for the version given on the command line.

    Returns
    -------
    int
        0 when done, 2 for a version that is not newer than the current one.
    """
    parser = argparse.ArgumentParser(description="Prepare a release: versions and changelog.")
    parser.add_argument("version", help="the new version, X.Y.Z")
    new = parser.parse_args().version.removeprefix("v")
    parse_version(new)
    current = re.search(r'(?m)^version = "([^"]+)"$', PACKAGES[0].read_text())
    if current is None:
        raise SystemExit(f"no version in {PACKAGES[0]}")
    if parse_version(new) <= parse_version(current[1]):
        print(f"{new} is not newer than {current[1]}")
        return 2
    # Every file this run touches, as it was, so a failure part way leaves none of them
    # half-bumped and the same command can simply be run again.
    touched = [*PACKAGES, BRIEFCASE, PLUGIN_MANIFEST, *PLUGIN_REFS, ROOT / "uv.lock", CHANGELOG]
    before = {path: path.read_bytes() for path in touched}  # bytes: line endings kept
    try:
        for path in PACKAGES:
            path.write_text(set_project_version(path.read_text(), new))
        BRIEFCASE.write_text(set_briefcase_version(BRIEFCASE.read_text(), new))
        PLUGIN_MANIFEST.write_text(set_plugin_version(PLUGIN_MANIFEST.read_text(), new))
        for path in PLUGIN_REFS:
            path.write_text(set_plugin_ref(path.read_text(), new))
        subprocess.run(["uv", "lock"], cwd=ROOT, check=True)  # noqa: S607 - uv from PATH, as in CI
        text = CHANGELOG.read_text()
        first = text.index("\n## ")
        section = changelog_section(new, _subjects_since_last_tag())
        CHANGELOG.write_text(text[: first + 1] + "\n" + section + text[first:])
    except BaseException:
        for path, data in before.items():
            path.write_bytes(data)
        print("Failed; every file is back as it was.")
        raise
    print(f"Set {new} in {len(touched) - 2} files, relocked, and drafted its CHANGELOG.md section.")
    print("Next: edit the section, commit on a branch, merge the pull request, then:")
    print(f"  git tag v{new} && git push origin v{new}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
