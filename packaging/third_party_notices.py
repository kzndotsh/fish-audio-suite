"""Write the license notices of everything a fish-voice build ships.

Run it with the Python of the environment being packaged, after its dependencies are
installed and before any build tool is, so it lists exactly what ships:

    build/binary/venv/bin/python packaging/third_party_notices.py THIRD_PARTY_NOTICES.txt

It lists every installed distribution except this project's own, with its license and the
full text of each license file the distribution ships, then adds what pip does not see:
CPython, PortAudio and the PyInstaller bootloader. It exits 1 when a distribution is under
a GPL-family license, which a binary release would have to handle differently.
"""

from __future__ import annotations

import re
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

_OWN = re.compile(r"^fish-audio-suite", re.IGNORECASE)
_LICENSE_FILE = re.compile(r"(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", re.IGNORECASE)
# GPL, LGPL, AGPL and their spellings in legacy License fields (GPLv3, LGPLv2+), and the
# long names.
_COPYLEFT = re.compile(
    r"(?<![A-Za-z])(A|L)?GPL|GNU (Affero |Lesser |Library )?General Public", re.IGNORECASE
)
_RULE = "=" * 78

# PortAudio ships inside the sounddevice wheel on macOS and Windows, and is copied from the
# build machine on Linux; neither carries its license as Python metadata.
_PORTAUDIO = """PortAudio Portable Real-Time Audio Library
Copyright (c) 1999-2011 Ross Bencina and Phil Burk

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE."""

_BOOTLOADER = """The fish-voice executable starts through the PyInstaller bootloader, which is
licensed under the GNU General Public License version 2 with the PyInstaller bootloader
exception. The exception allows the bootloader to be distributed with programs under any
license, so it places no terms on fish-voice. https://pyinstaller.org/en/stable/license.html"""


def _license_of(dist: metadata.Distribution) -> str:
    meta = dist.metadata
    expression = (meta.get("License-Expression") or "").strip()
    if expression:
        return expression
    classifiers = [
        line.split("::")[-1].strip()
        for line in meta.get_all("Classifier") or []
        if line.startswith("License ::")
    ]
    if classifiers:
        return "; ".join(classifiers)
    first = (meta.get("License") or "").strip().splitlines()
    return first[0] if first else "unknown"


def _license_texts(dist: metadata.Distribution) -> list[tuple[str, str]]:
    texts: list[tuple[str, str]] = []
    for file in dist.files or []:
        if not _LICENSE_FILE.search(file.name):
            continue
        path = Path(str(dist.locate_file(file)))
        if path.is_file():
            texts.append((str(file), path.read_text(encoding="utf-8", errors="replace").strip()))
    return texts


def _python_license() -> str:
    found = Path(sysconfig.get_paths()["stdlib"]) / "LICENSE.txt"
    if found.is_file():
        return found.read_text(encoding="utf-8", errors="replace").strip()
    return "Python Software Foundation License Version 2. https://docs.python.org/3/license.html"


def notices() -> tuple[str, list[str]]:
    """Build the notices file and list the distributions under a copyleft license.

    Returns
    -------
    tuple of str and list of str
        The file's text, and ``name version: license`` for each copyleft distribution.
    """
    dists = sorted(
        (d for d in metadata.distributions() if not _OWN.match(d.metadata["Name"] or "")),
        key=lambda d: (d.metadata["Name"] or "").lower(),
    )
    copyleft: list[str] = []
    summary: list[str] = []
    bodies: list[str] = []
    for dist in dists:
        name, version, license_ = dist.metadata["Name"], dist.version, _license_of(dist)
        if _COPYLEFT.search(license_):
            copyleft.append(f"{name} {version}: {license_}")
        summary.append(f"  {name} {version}: {license_}")
        texts = _license_texts(dist)
        section = [_RULE, f"{name} {version}", f"License: {license_}", _RULE]
        section += [f"--- {path} ---\n{text}" for path, text in texts] or [
            "(no license file in the distribution; see its project page)"
        ]
        bodies.append("\n\n".join(section))
    python = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    summary += [
        f"  CPython {python}: PSF-2.0",
        "  PortAudio V19: MIT",
        "  PyInstaller bootloader: GPL-2.0 with the bootloader exception (binaries only)",
    ]
    bodies += [
        "\n\n".join([_RULE, f"CPython {python}", "License: PSF-2.0", _RULE, _python_license()]),
        "\n\n".join([_RULE, "PortAudio V19", "License: MIT", _RULE, _PORTAUDIO]),
        "\n\n".join([_RULE, "PyInstaller bootloader", _RULE, _BOOTLOADER]),
    ]
    head = (
        "fish-voice ships the following third-party software. Each part keeps its own\n"
        "license, reproduced in full below. fish-voice itself is under the MIT license in\n"
        "LICENSE.\n\n" + "\n".join(summary)
    )
    return "\n\n\n".join([head, *bodies]) + "\n", copyleft


def main() -> int:
    """Write the file named on the command line, or report the copyleft distributions.

    Returns
    -------
    int
        0 when written, 1 when a distribution is under a GPL-family license, 2 on misuse.
    """
    if len(sys.argv) != 2:
        sys.stderr.write("usage: python packaging/third_party_notices.py <output file>\n")
        return 2
    text, copyleft = notices()
    if copyleft:
        sys.stderr.write("GPL-family licenses in the shipped set:\n  " + "\n  ".join(copyleft) + "\n")
        return 1
    Path(sys.argv[1]).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
