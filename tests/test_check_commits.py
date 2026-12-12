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
        "feat(plugin): add the fish-voice plugin",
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


def test_a_subject_over_100_characters_is_refused() -> None:
    check = _script("check_commits")
    ok = "feat(voice): " + "a" * (100 - len("feat(voice): "))
    assert check.bad_subjects([ok]) == []
    assert check.bad_subjects([ok + "a"]) == [ok + "a"]


def test_the_pull_request_number_github_appends_does_not_count_toward_the_limit() -> None:
    ok = "feat(voice): " + "a" * (100 - len("feat(voice): "))
    assert _script("check_commits").bad_subjects([f"{ok} (#154)"]) == []


def test_a_capitalised_subject_is_refused() -> None:
    check = _script("check_commits")
    assert check.bad_subjects(["fix(voice): Keep the words"]) == ["fix(voice): Keep the words"]
    assert check.bad_subjects(["fix(voice): `Foo` keeps its case"]) == []
    assert check.bad_subjects(["fix(voice): 3 retries are enough"]) == []
    assert check.bad_subjects(["docs: README covers the install"]) == []
    assert check.bad_subjects(["fix(proxy): HTTP 429 carries Retry-After"]) == []
    assert check.bad_subjects(["ci: Add a job"]) == ["ci: Add a job"]
    assert check.bad_subjects(["ci: A job"]) == ["ci: A job"]
    assert check.bad_subjects(["ci: Fish, the job"]) == ["ci: Fish, the job"]


@pytest.mark.parametrize(
    "subject",
    [
        "docs: CI: what the gate runs",
        "docs: HTTP/2 is not supported",
        "docs: README, then the install",
        "fix(proxy): /health answers while warming up",
        "fix(voice): (optional) keys no longer warn",
    ],
)
def test_an_acronym_or_punctuation_first_word_passes(subject: str) -> None:
    assert _script("check_commits").bad_subjects([subject]) == []


def test_a_trailing_period_is_refused() -> None:
    check = _script("check_commits")
    assert check.bad_subjects(["fix(voice): keep the words."]) == ["fix(voice): keep the words."]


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


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("# git's comment comes first\nfeat(voice): a subject\n\nThe body.\n", 0),
        ("fix(vocie): a typo in the scope\n\n# Please enter the commit message\n", 1),
        ("fixup! anything at all\n", 0),
        ("# only comments, so git aborts the commit itself\n", 0),
    ],
)
def test_the_commit_msg_hook_checks_the_subject_git_keeps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, message: str, code: int
) -> None:
    script = _script("check_commits")
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(message, encoding="utf-8")
    monkeypatch.setattr(script.sys, "argv", ["check_commits.py", "--message-file", str(path)])
    assert script.main() == code


@pytest.mark.parametrize(
    ("title", "code"),
    [("ci: accept only the documented commit scopes", 0), ("Fish December update", 1)],
)
def test_a_pull_request_title_is_checked_like_a_subject(
    monkeypatch: pytest.MonkeyPatch, title: str, code: int
) -> None:
    script = _script("check_commits")
    monkeypatch.setattr(script.sys, "argv", ["check_commits.py", "--title", title])
    assert script.main() == code
