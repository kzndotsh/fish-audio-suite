"""Check that each built wheel ships the data files its package needs at run time.

    uv build --all --out-dir dist && python3 scripts/check_wheels.py dist

A data file left out of the wheel works from a checkout and fails once installed: the voice TUI
needs ``tui.tcss`` to draw, and every package promises types with ``py.typed``.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

REQUIRED = {
    "fish_audio_suite_kit": ["fish_audio_suite_kit/py.typed"],
    "fish_audio_suite_proxy": ["fish_audio_suite_proxy/py.typed"],
    "fish_audio_suite_daemon": ["fish_audio_suite_daemon/py.typed"],
    "fish_audio_suite_voice": [
        "fish_audio_suite_voice/py.typed",
        "fish_audio_suite_voice/cli/tui.tcss",
    ],
}


def missing_files(dist: Path, only: tuple[str, ...] = ()) -> list[str]:
    """Return the required files each wheel in ``dist`` lacks, as ``wheel: path``.

    Parameters
    ----------
    dist : Path
        The directory ``uv build`` wrote the wheels to.
    only : tuple of str, optional
        Check just these distributions (import names); all when empty.

    Returns
    -------
    list of str
        One entry per absent file, per distribution with no wheel, and per distribution
        with more than one (a stale ``dist/``).
    """
    problems: list[str] = []
    for name, files in REQUIRED.items():
        if only and name not in only:
            continue
        wheels = sorted(dist.glob(f"{name}-*.whl"))
        if not wheels:
            problems.append(f"{name}: no wheel in {dist}")
            continue
        if len(wheels) > 1:
            names = ", ".join(w.name for w in wheels)
            problems.append(
                f"{name}: more than one wheel in {dist} ({names}); clear the stale ones"
            )
            continue
        with zipfile.ZipFile(wheels[0]) as wheel:
            have = set(wheel.namelist())
        problems += [f"{wheels[0].name}: {path}" for path in files if path not in have]
    return problems


def main() -> int:
    """Check the wheels in the directory named on the command line, every distribution or only those named after it.

    Returns
    -------
    int
        0 when every wheel holds its files, 1 otherwise, 2 on misuse.
    """
    if len(sys.argv) < 2 or not set(sys.argv[2:]) <= set(REQUIRED):
        print("usage: check_wheels.py DIST_DIR [DISTRIBUTION ...]")
        return 2
    problems = missing_files(Path(sys.argv[1]), tuple(sys.argv[2:]))
    if problems:
        print("A wheel is missing a file it needs once installed:")
        print("\n".join(f"  {problem}" for problem in problems))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
