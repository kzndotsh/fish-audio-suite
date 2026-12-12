r"""Check that commit subjects follow Conventional Commits with a known scope.

    uv run python scripts/check_commits.py origin/main          # commits not on main
    uv run python scripts/check_commits.py --message-file F     # one message, as git hands it
    uv run python scripts/check_commits.py --title "feat: ..."  # a pull request title

`just release-prep` drafts the changelog from commit subjects, and GitHub's generated
release notes list pull request titles, so one that does not parse drops out of the notes
or reads wrong in them. CI checks every commit and the title of each pull request; the
`commit-msg` hook in lefthook.yml checks each message as it is written. Merge commits are
skipped: GitHub writes their subjects.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# The same shape scripts/release_prep.py reads, with the types it may meet.
TYPES = (
    "build",
    "chore",
    "ci",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "revert",
    "style",
    "test",
)
# The part of the repository a commit touches. The changelog prints it before the
# subject, so a typo would reach the release notes. A sub-scope after a slash, such as
# voice/tts, is free. Leave the scope off for work across several of them.
SCOPES = (
    "kit",
    "proxy",
    "voice",
    "daemon",
    "plugin",
    "examples",
    "scripts",
    "packaging",
    "release",
    "docker",
    "nix",
    "deps",
)
COMMIT = re.compile(
    rf"^(?:{'|'.join(TYPES)})(?:\((?:{'|'.join(SCOPES)})(?:/[a-z0-9][a-z0-9._-]*)*\))?!?: \S.*$"
)


MAX_SUBJECT = 100
# GitHub appends the pull request number when it squashes, so it does not count.
_PR_SUFFIX = re.compile(r" \(#\d+\)$")
_FIRST = re.compile(r"^[^:]*: (?P<first>.)")


def _lower_start(char: str, text: str) -> bool:
    # Not a capital letter, or a first word that is an acronym (README, HTTP/2, CI:).
    if not char.isupper():
        return True
    word = re.match(r"[A-Za-z0-9]+", text.split(": ", 1)[1])
    return word is not None and re.fullmatch(r"[A-Z0-9]{2,}s?", word[0]) is not None


def subject_problem(subject: str) -> str | None:
    """Say what is wrong with a subject beyond its type and scope.

    Parameters
    ----------
    subject : str
        One commit subject that already parses as ``type(scope)!: subject``.

    Returns
    -------
    str or None
        The reason, or None when the subject is fine.
    """
    text = _PR_SUFFIX.sub("", subject)
    first = _FIRST.match(text)
    if len(text) > MAX_SUBJECT:
        return f"{len(text)} characters, over the {MAX_SUBJECT} limit"
    if first and not _lower_start(first["first"], text):
        return "starts with a capital: begin lower case, with an acronym such as HTTP, or a `code` name"
    if text.endswith("."):
        return "ends with a period"
    return None


def bad_subjects(subjects: list[str]) -> list[str]:
    """Return the subjects that are not ``type(scope)!: subject`` with a known scope.

    Parameters
    ----------
    subjects : list of str
        Commit subjects.

    Returns
    -------
    list of str
        The ones that do not parse, or are over 100 characters, start with a capital
        or end with a period, in the order given.
    """
    return [
        subject
        for subject in subjects
        if not COMMIT.match(subject) or subject_problem(subject) is not None
    ]


# Subjects git writes for a commit that is folded into another before the branch merges
# (git commit --fixup, --squash): the hook lets them through, CI does not.
_FOLDED = ("fixup! ", "squash! ", "amend! ")


def _message_subject(path: str) -> str:
    # The first line that is not one of git's # comments, as git would keep it.
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            return line
    return ""


def _branch_subjects(base: str) -> list[str]:
    # git from PATH with this script's own arguments and the base the caller named.
    return subprocess.run(  # noqa: S603
        ["git", "log", "--no-merges", "--format=%s", f"{base}..HEAD"],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def main() -> int:
    """Check the branch, the commit message or the pull request title the caller names.

    Returns
    -------
    int
        0 when every subject parses, 1 otherwise, 2 on misuse.
    """
    parser = argparse.ArgumentParser(description="Check Conventional Commit subjects.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("base", nargs="?", help="check the commits after this, such as origin/main")
    what.add_argument("--message-file", help="check one commit message (the commit-msg hook)")
    what.add_argument("--title", help="check a pull request title")
    args = parser.parse_args()
    if args.message_file is not None:
        subject = _message_subject(args.message_file)
        subjects = [] if subject.startswith(_FOLDED) or not subject else [subject]
    elif args.title is not None:
        subjects = [args.title]
    else:
        subjects = _branch_subjects(args.base)
    bad = bad_subjects(subjects)
    if bad:
        print("These are not Conventional Commits (type(scope): subject):")
        for subject in bad:
            reason = subject_problem(subject) if COMMIT.match(subject) else None
            print(f"  {subject}" + (f"  <- {reason}" if reason else ""))
        print(f"Allowed types: {', '.join(TYPES)}.")
        print(
            f"Subjects are at most {MAX_SUBJECT} characters, start lower case (or with an "
            "acronym such as HTTP or a `code` name) and have no final period."
        )
        print(f"Allowed scopes: {', '.join(SCOPES)}, or none. See CONTRIBUTING.md.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
