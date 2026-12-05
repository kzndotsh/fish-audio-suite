"""Rules the contributors' docs used to state in prose, checked mechanically.

Each test names the rule and the file to fix, so a failure explains itself.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from functools import cache
from pathlib import Path

import pytest

from fish_audio_suite_proxy.settings import DEFAULT_GRACEFUL_S

ROOT = Path(__file__).resolve().parents[1]
KIT_SRC = ROOT / "packages" / "kit" / "src"
KIT_PACKAGE = KIT_SRC / "fish_audio_suite_kit"
VOICE_SRC = ROOT / "packages" / "voice" / "src" / "fish_audio_suite_voice"


def _modules(base: Path) -> list[Path]:
    return sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


# The packages whose ``from pkg import name`` is expanded to ``pkg.name`` by ``_imports``.
_EXPANDED_ROOTS: dict[str, Path] = {
    "fish_audio_suite_kit": KIT_PACKAGE,
    "fish_audio_suite_voice": VOICE_SRC,
}


@cache
def _root_exports(package: Path) -> frozenset[str]:
    tree = ast.parse((package / "__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return frozenset(ast.literal_eval(node.value))
    return frozenset()


def _imports(path: Path) -> list[tuple[str, int]]:
    """Return ``(module, line)`` for every import in a file, absolute imports only.

    For kit and voice, ``from pkg.sub import name`` also reports ``pkg.sub.name`` when that
    is a module on disk and the root does not export something of that name, because
    it then loads the submodule just as ``import pkg.name`` does. ``scrub_tts`` is
    both a module and a root function, and the root function wins.
    """
    found: list[tuple[str, int]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.module, node.lineno))
            root, _, rest = node.module.partition(".")
            package = _EXPANDED_ROOTS.get(root)
            if package is not None:
                folder = package.joinpath(*rest.split(".")) if rest else package
                exports: frozenset[str] = frozenset() if rest else _root_exports(package)
                found.extend(
                    (f"{node.module}.{alias.name}", node.lineno)
                    for alias in node.names
                    if (folder / f"{alias.name}.py").exists() and alias.name not in exports
                )
    return found


def _in_voice(path: Path) -> str:
    return path.relative_to(VOICE_SRC).as_posix()


def _reads_environment(path: Path) -> list[int]:
    """Return the lines where a file reads ``os.environ`` or calls ``os.getenv``.

    Aliases are followed (``import os as host``, ``from os import environ as env``),
    and a mention in a docstring or comment is not a read.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    os_names: set[str] = set()
    env_names: set[str] = set()
    getenv_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            os_names.update(a.asname or a.name for a in node.names if a.name == "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os" and node.level == 0:
            for alias in node.names:
                target = alias.asname or alias.name
                if alias.name in {"environ", "environb"}:
                    env_names.add(target)
                elif alias.name in {"getenv", "getenvb"}:
                    getenv_names.add(target)
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in os_names and node.attr in {
                "environ",
                "environb",
                "getenv",
                "getenvb",
            }:
                lines.append(node.lineno)
        elif isinstance(node, ast.Name) and node.id in env_names | getenv_names:
            lines.append(node.lineno)
    return lines


def test_the_justfile_and_the_ci_action_use_the_same_coverage_floors() -> None:
    """Keep ``justfile`` and ``.github/actions/gates/action.yml`` equal."""
    pattern = re.compile(
        r'(?:--include="(?P<what>[^"]+)" )?--fail-under=(?P<n>\d+)|--cov-fail-under=(?P<total>\d+)'
    )

    def floors(path: Path) -> dict[str, int]:
        out: dict[str, int] = {}
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            if match["total"]:
                out["total"] = int(match["total"])
            else:
                out[match["what"]] = int(match["n"])
        return out

    just = floors(ROOT / "justfile")
    action = floors(ROOT / ".github" / "actions" / "gates" / "action.yml")
    assert len(just) == 4, (
        f"expected a total and three package floors in the justfile, found {just}"
    )
    assert just == action, f"coverage floors differ: justfile {just}, gates action {action}"


def test_kit_imports_only_the_standard_library() -> None:
    """Kit has no runtime dependencies, so every import resolves to the stdlib or to kit."""
    allowed = set(sys.stdlib_module_names) | {"fish_audio_suite_kit"}
    offenders = [
        f"{path.relative_to(ROOT)}:{line} imports {module}"
        for path in _modules(KIT_SRC)
        for module, line in _imports(path)
        if module.split(".")[0] not in allowed
    ]
    assert not offenders, "kit must stay pure text and dependency-free:\n" + "\n".join(offenders)


def test_proxy_and_voice_import_kit_only_through_its_root() -> None:
    """A submodule or private kit import breaks the curated, golden-checked API."""
    offenders = [
        f"{path.relative_to(ROOT)}:{line} imports {module}"
        for package in ("proxy", "voice")
        for path in _modules(ROOT / "packages" / package)
        if ".venv" not in path.parts
        for module, line in _imports(path)
        if module.startswith("fish_audio_suite_kit.")
    ]
    assert not offenders, "import from fish_audio_suite_kit, never a submodule:\n" + "\n".join(
        offenders
    )


_CUE_FLAG_CALLS = frozenset({"scrub_tts", "normalize_cues", "tts_hold_at"})
_CUE_FLAGS = frozenset({"lead", "official", "directed", "paired_tags"})


def _called_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _loose_cue_flags(path: Path) -> list[str]:
    """Return each call that hands kit a cue flag by hand or asks whether a model is directed."""
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        name = _called_name(node)
        if name in {"takes_directions", "takes_paired_tags"}:
            found.append(f"{node.lineno} calls {name}")
        elif name in _CUE_FLAG_CALLS:
            flags = sorted(k.arg for k in node.keywords if k.arg in _CUE_FLAGS)
            if flags:
                found.append(f"{node.lineno} passes {', '.join(flags)} to {name}")
    return found


def test_proxy_and_voice_shape_cues_through_one_cue_style() -> None:
    """Shape with ``CueStyle``, so the flags and the step order cannot differ between callers."""
    offenders = [
        f"{path.relative_to(ROOT)}:{where}"
        for package in ("proxy", "voice")
        for path in _modules(ROOT / "packages" / package / "src")
        for where in _loose_cue_flags(path)
    ]
    assert not offenders, (
        "build one CueStyle (CueStyle.for_model) and call its shape or hold_at:\n"
        + "\n".join(offenders)
    )


def test_the_nixos_module_default_matches_the_proxy_graceful_shutdown() -> None:
    """The module's drain time must equal ``DEFAULT_GRACEFUL_S``; its timeouts add 10 s to it."""
    nix = (ROOT / "nix" / "module.nix").read_text(encoding="utf-8")
    block = nix[nix.index("gracefulShutdownSeconds = lib.mkOption") :]
    default = re.search(r"default = (\d+);", block)
    assert default, "could not find the gracefulShutdownSeconds default in nix/module.nix"
    assert int(default[1]) == DEFAULT_GRACEFUL_S


def test_the_briefcase_app_packages_the_voice_version() -> None:
    # The installer pins this version of the voice wheel. Fix packaging/briefcase/pyproject.toml.
    voice = tomllib.loads((ROOT / "packages" / "voice" / "pyproject.toml").read_text())
    briefcase = tomllib.loads((ROOT / "packaging" / "briefcase" / "pyproject.toml").read_text())
    version = voice["project"]["version"]
    app = briefcase["tool"]["briefcase"]
    assert app["version"] == version
    assert app["app"]["fish-voice"]["requires"] == [f"fish-audio-suite-voice[cli,tui]=={version}"]


def test_every_license_copy_matches_the_root_license() -> None:
    # Each package's wheel must hold its own copy (PEP 639 keeps license files inside the
    # package). Copy the root LICENSE over the one named. The installers copy it in CI.
    root = (ROOT / "LICENSE").read_bytes()
    copies = [ROOT / "packages" / name / "LICENSE" for name in ("kit", "proxy", "voice")]
    assert [path for path in copies if path.read_bytes() != root] == []


def test_voice_reads_the_environment_only_in_its_settings_layer() -> None:
    """Settings are read through ``config.env``, and only by the settings and the tune modules.

    The rest take arguments. ``logutil.debug``, ``logutil.format`` and ``config.dotenv`` are the
    documented exceptions: the debug level, ``NO_COLOR``, and writing a dotenv file into the
    environment.
    """
    allowed = {"config/env.py", "logutil/debug.py", "logutil/format.py", "config/dotenv.py"}
    offenders = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in _modules(VOICE_SRC)
        if _in_voice(path) not in allowed
        for line in _reads_environment(path)
    ]
    assert not offenders, "read settings through config.env and pass them down:\n" + "\n".join(
        offenders
    )
    readers = {"config/settings.py", "config/tune.py", "llm/tune.py", "tts/tune.py"}
    callers = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in _modules(VOICE_SRC)
        if _in_voice(path) not in readers
        for module, line in _imports(path)
        if module == "fish_audio_suite_voice.config.env"
    ]
    assert not callers, "only config.settings and the tune modules read settings:\n" + "\n".join(
        callers
    )


def test_imports_reports_a_voice_module_loaded_from_the_root(tmp_path: Path) -> None:
    """``from fish_audio_suite_voice.config import env`` counts as importing ``config.env``."""
    source = tmp_path / "caller.py"
    source.write_text(
        "from fish_audio_suite_voice import FishSpeaker\n"
        "from fish_audio_suite_voice.config import env\n",
        encoding="utf-8",
    )
    modules = [module for module, _ in _imports(source)]
    assert "fish_audio_suite_voice.config.env" in modules
    assert "fish_audio_suite_voice.FishSpeaker" not in modules


def _is_terminal_write(node: ast.Call | ast.Attribute) -> bool:
    if isinstance(node, ast.Call):
        return isinstance(node.func, ast.Name) and node.func.id == "print"
    return (
        isinstance(node.value, ast.Name)
        and node.value.id == "sys"
        and node.attr in {"stdout", "stderr"}
    )


def _writes_to_the_terminal(path: Path) -> list[int]:
    """Return the lines that call ``print`` or touch ``sys.stdout`` or ``sys.stderr``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call | ast.Attribute) and _is_terminal_write(node)
    )


def test_the_voice_session_reports_through_events_and_never_writes_to_the_terminal() -> None:
    """A full-screen display owns the terminal, so session code reports through ``session.events``.

    Only the plain display, the logging modules, the startup in ``cli.main`` and the raw
    stdout audio sink may write to a stream.
    """
    allowed = {
        "cli/console_sink.py",
        "logutil/debug.py",
        "logutil/format.py",
        "logutil/file.py",
        "logutil/setup.py",
        "cli/main.py",
        "tts/playback.py",
    }
    offenders = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in _modules(VOICE_SRC)
        if _in_voice(path) not in allowed
        for line in _writes_to_the_terminal(path)
    ]
    assert not offenders, (
        "emit an event (events.notice, or a new event) instead of writing to the terminal; "
        "console_sink prints it:\n" + "\n".join(offenders)
    )


@pytest.mark.parametrize(
    ("package", "extra"),
    [
        ("textual", "tui"),
        ("websockets", "fish-realtime"),
        ("pysilero-vad", "silero"),
    ],
)
def test_an_extras_version_bound_is_the_same_in_the_extra_and_the_test_group(
    package: str, extra: str
) -> None:
    """An extra and the root test group each name its package; keep the bounds equal."""

    def bound(requirements: list[str]) -> str:
        return next(r.replace(" ", "") for r in requirements if r.lower().startswith(package))

    root = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    voice = tomllib.loads((ROOT / "packages" / "voice" / "pyproject.toml").read_text("utf-8"))
    assert bound(root["dependency-groups"]["test"]) == bound(
        voice["project"]["optional-dependencies"][extra]
    ), f"keep the {package} bound in packages/voice/pyproject.toml and the root test group equal"


@cache
def _layer_rows(contract_id: str) -> list[list[str]]:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for contract in config["tool"]["importlinter"]["contracts"]:
        if contract["id"] == contract_id:
            return [[name.strip() for name in row.split(":")] for row in contract["layers"]]
    pytest.fail(f"pyproject.toml has no import-linter contract {contract_id!r}")


@pytest.mark.parametrize(
    ("contract_id", "package"),
    [("voice-direction", VOICE_SRC), ("kit-layers", KIT_PACKAGE)],
)
def test_every_module_sits_in_exactly_one_row_of_its_layers_contract(
    contract_id: str, package: Path
) -> None:
    """import-linter checks only the modules a layers contract lists; an unlisted one is free."""
    rows = _layer_rows(contract_id)
    listed = [name for row in rows for name in row]
    on_disk = sorted(
        ".".join(p.relative_to(package).with_suffix("").parts)
        for p in package.rglob("*.py")
        if p.stem != "__init__" and "__pycache__" not in p.parts
    )
    missing = [name for name in on_disk if name not in listed]
    twice = sorted({name for name in listed if listed.count(name) > 1})
    gone = sorted(set(listed) - set(on_disk))
    assert not missing, (
        f"{', '.join(missing)} not in any row of {contract_id} in pyproject.toml: "
        "put each in the lowest row it fits"
    )
    assert not twice, f"{', '.join(twice)} in more than one row of {contract_id}"
    assert not gone, (
        f"{contract_id} lists {', '.join(gone)}, which is not a module of {package.name}"
    )
