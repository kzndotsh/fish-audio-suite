r"""Check that every commit on a branch follows Conventional Commits.

    uv run python scripts/check_commits.py origin/main          # commits not on main

`just release-prep` drafts the changelog from these subjects, so one that does not parse
drops out of the release notes without a word. CI runs this on every pull request. Merge
commits are skipped: GitHub writes their subjects.
"""

from __future__ import annotations

import re
import subprocess
import sys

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
COMMIT = re.compile(rf"^(?:{'|'.join(TYPES)})(?:\([a-z0-9][a-z0-9/._-]*\))?!?: \S.*$")


def bad_subjects(subjects: list[str]) -> list[str]:
    """Return the subjects that are not ``type(scope)!: subject``.

    Parameters
    ----------
    subjects : list of str
        Commit subjects.

    Returns
    -------
    list of str
        The ones that do not parse, in the order given.
    """
    return [subject for subject in subjects if not COMMIT.match(subject)]


def main() -> int:
    """Check the commits between the base named on the command line and HEAD.

    Returns
    -------
    int
        0 when every subject parses, 1 otherwise, 2 on misuse.
    """
    if len(sys.argv) != 2:
        print("usage: python scripts/check_commits.py <base, such as origin/main>")
        return 2
    # git from PATH with this script's own arguments and the base the caller named.
    log = subprocess.run(  # noqa: S603
        ["git", "log", "--no-merges", "--format=%s", f"{sys.argv[1]}..HEAD"],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    bad = bad_subjects(log.splitlines())
    if bad:
        print("These commit subjects are not Conventional Commits (type(scope): subject):")
        print("\n".join(f"  {subject}" for subject in bad))
        print(f"Allowed types: {', '.join(TYPES)}. Reword them with git rebase -i.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
