"""packaging/third_party_notices.py lists what a build ships and refuses a GPL dependency."""

from __future__ import annotations

import importlib.util
from email.message import Message
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "third_party_notices", ROOT / "packaging" / "third_party_notices.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Dist:
    """A stand-in distribution with metadata and no files."""

    def __init__(self, name: str, license_: str, field: str = "License-Expression") -> None:
        self.metadata = Message()
        self.metadata["Name"] = name
        self.metadata[field] = license_
        self.version = "1.0"
        self.files: list[Any] = []


def _with(monkeypatch: pytest.MonkeyPatch, script: ModuleType, *dists: _Dist) -> None:
    monkeypatch.setattr(script.metadata, "distributions", lambda: list(dists))


def test_the_notices_list_dependencies_and_the_bundled_runtime_but_not_this_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _script()
    _with(
        monkeypatch,
        script,
        _Dist("numpy", "BSD-3-Clause"),
        _Dist("fish-audio-suite-voice", "MIT"),
    )
    text, copyleft = script.notices()
    assert copyleft == []
    assert "numpy 1.0: BSD-3-Clause" in text
    assert "fish-audio-suite-voice" not in text
    for bundled in ("CPython", "PortAudio V19: MIT", "PyInstaller bootloader"):
        assert bundled in text


@pytest.mark.parametrize(
    "license_",
    [
        "GPL-3.0-only",
        "LGPL-2.1-or-later",
        "AGPL-3.0",
        "GPLv3",  # legacy License fields, as _license_of returns them verbatim
        "LGPLv2+",
        "GNU Library General Public License",
    ],
)
def test_a_gpl_family_dependency_stops_the_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, license_: str
) -> None:
    script = _script()
    _with(monkeypatch, script, _Dist("numpy", "BSD-3-Clause"), _Dist("copyleft-lib", license_))
    out = tmp_path / "notices.txt"
    monkeypatch.setattr(script.sys, "argv", ["third_party_notices.py", str(out)])
    assert script.main() == 1
    assert not out.exists()


@pytest.mark.parametrize("license_", ["GPLv3", "LGPLv2+", "GNU General Public License v2"])
def test_a_gpl_license_in_the_legacy_license_field_stops_the_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, license_: str
) -> None:
    # No License-Expression and no classifier: _license_of falls back to the License field.
    script = _script()
    _with(monkeypatch, script, _Dist("old-lib", license_, field="License"))
    out = tmp_path / "notices.txt"
    monkeypatch.setattr(script.sys, "argv", ["third_party_notices.py", str(out)])
    assert script.main() == 1
    assert not out.exists()
