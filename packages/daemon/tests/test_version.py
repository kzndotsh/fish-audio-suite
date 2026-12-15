"""The build fingerprint that tells ``start`` a running daemon has old code."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from fish_audio_suite_daemon import _version


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    folder = tmp_path / "fake_voice_pkg"
    folder.mkdir()
    (folder / "__init__.py").write_text("")
    (folder / "engine.py").write_text("SPEED = 1\n")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    importlib.invalidate_caches()
    monkeypatch.setattr(_version, "_PACKAGES", ("fake_voice_pkg",))
    yield folder
    sys.modules.pop("fake_voice_pkg", None)


def test_the_build_is_the_version_plus_a_source_hash(package: Path) -> None:
    version, _, digest = _version.read_build().partition("+")
    assert version == _version.read_version().partition("+")[0]
    assert len(digest.rpartition("+")[2]) == 16


def test_an_edited_source_file_changes_the_build(package: Path) -> None:
    before = _version.read_build()
    assert _version.read_build() == before  # stable while nothing changes
    (package / "engine.py").write_text("SPEED = 2\n")
    assert _version.read_build() != before


def test_a_new_source_file_changes_the_build(package: Path) -> None:
    before = _version.read_build()
    (package / "holding.py").write_text("PHRASES = ()\n")
    assert _version.read_build() != before


def test_a_missing_package_still_hashes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_version, "_PACKAGES", ("no_such_package_here",))
    digest = _version.read_build().rpartition("+")[2]
    assert len(digest) == 16
    assert int(digest, 16) >= 0
