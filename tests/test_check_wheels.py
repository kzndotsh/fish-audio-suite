"""scripts/check_wheels.py names a data file a wheel lacks."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_wheels", ROOT / "scripts" / "check_wheels.py")
assert _spec is not None
assert _spec.loader is not None
check_wheels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_wheels)


def _wheels(dist: Path, *, without: str = "") -> None:
    for name, files in check_wheels.REQUIRED.items():
        with zipfile.ZipFile(dist / f"{name}-0.2.0-py3-none-any.whl", "w") as wheel:
            for path in files:
                if path != without:
                    wheel.writestr(path, "")


def test_wheels_with_their_data_files_pass(tmp_path: Path) -> None:
    _wheels(tmp_path)
    assert check_wheels.missing_files(tmp_path) == []


def test_a_voice_wheel_without_the_tui_stylesheet_is_named(tmp_path: Path) -> None:
    _wheels(tmp_path, without="fish_audio_suite_voice/cli/tui.tcss")
    assert check_wheels.missing_files(tmp_path) == [
        "fish_audio_suite_voice-0.2.0-py3-none-any.whl: fish_audio_suite_voice/cli/tui.tcss"
    ]


def test_a_missing_wheel_is_named(tmp_path: Path) -> None:
    assert len(check_wheels.missing_files(tmp_path)) == 3


def test_a_stale_second_wheel_of_one_distribution_is_named(tmp_path: Path) -> None:
    _wheels(tmp_path)
    (tmp_path / "fish_audio_suite_kit-0.1.0-py3-none-any.whl").write_bytes(b"")
    problems = check_wheels.missing_files(tmp_path)
    assert len(problems) == 1
    assert "more than one wheel" in problems[0]


def test_only_the_named_distributions_are_checked(tmp_path: Path) -> None:
    _wheels(tmp_path)
    (tmp_path / "fish_audio_suite_proxy-0.2.0-py3-none-any.whl").unlink()
    only = ("fish_audio_suite_kit", "fish_audio_suite_voice")
    assert check_wheels.missing_files(tmp_path, only) == []
    assert len(check_wheels.missing_files(tmp_path)) == 1
