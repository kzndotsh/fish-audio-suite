"""scripts/check_commits.py accepts Conventional Commits and names every other subject."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "subject",
    [
        "feat(voice): duck a reply while Fish judges speech over it",
        "fix(voice)!: rename FISH_VOICE_X",
        "ci(release): publish the release only once every build is on it",
        "chore(deps): bump httpx from 0.28 to 0.29",
        "docs: first-run steps for a downloaded build",
        "build(packaging): ship notices",
        "fix(voice/tts): a sub-scope after a known scope",
    ],
)
def test_a_conventional_subject_passes(subject: str) -> None:
    assert _script("check_commits").bad_subjects([subject]) == []


@pytest.mark.parametrize(
    "subject",
    [
        "Fix the thing",
        "feature(voice): not a type",
        "fix(voice):missing space",
        "fix(Voice): scopes are lower case",
        "wip",
        "fix(vocie): a typo in the scope",
        "ci(ci): the type already says ci",
        "fix(build): build is a type, not a scope",
        "fix(kit,proxy): one scope or none",
        "fix(tts/voice): the first part must be a known scope",
    ],
)
def test_anything_else_is_named(subject: str) -> None:
    assert _script("check_commits").bad_subjects([subject]) == [subject]


def test_every_subject_that_passes_is_one_the_changelog_can_read() -> None:
    # A subject this check lets through must parse in release_prep, or it would vanish
    # from the drafted changelog after all.
    passing = "feat(voice/tts)!: one heard-turn record"
    assert _script("check_commits").bad_subjects([passing]) == []
    section = _script("release_prep").changelog_section("0.2.0", [passing])
    assert "voice/tts: one heard-turn record" in section


def test_contributing_lists_every_scope_the_check_accepts() -> None:
    table = (ROOT / "CONTRIBUTING.md").read_text().split("| Scope |", 1)[1].split("\n\n", 1)[0]
    listed = {cell.strip("` ") for row in table.splitlines()[2:] for cell in row.split("|")[1:2]}
    assert listed == set(_script("check_commits").SCOPES)
