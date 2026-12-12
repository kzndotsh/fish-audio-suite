"""Rules the contributors' docs used to state in prose, checked mechanically.

Each test names the rule and the file to fix, so a failure explains itself.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import tomllib
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

from fish_audio_suite_proxy.settings import DEFAULT_GRACEFUL_S

ROOT = Path(__file__).resolve().parents[1]
KIT_SRC = ROOT / "packages" / "kit" / "src"
KIT_PACKAGE = KIT_SRC / "fish_audio_suite_kit"
VOICE_SRC = ROOT / "packages" / "voice" / "src" / "fish_audio_suite_voice"
DAEMON_SRC = ROOT / "packages" / "daemon" / "src" / "fish_audio_suite_daemon"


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
    assert len(just) == 6, (
        f"expected a total, four package floors and the plugin scripts' in the justfile, found {just}"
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
        for package in ("proxy", "voice", "daemon")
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
        for package in ("proxy", "voice", "daemon")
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
    copies = [ROOT / "packages" / name / "LICENSE" for name in ("kit", "proxy", "voice", "daemon")]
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
    [
        ("voice-direction", VOICE_SRC),
        ("kit-layers", KIT_PACKAGE),
        ("daemon-direction", DAEMON_SRC),
    ],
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


PACKAGE_SOURCES = [ROOT / "packages" / name / "src" for name in ("kit", "proxy", "voice", "daemon")]
_ENV_MODULES = (
    ROOT / "packages" / "kit" / "src" / "fish_audio_suite_kit" / "config" / "env.py",
    VOICE_SRC / "config" / "env.py",
)


def _env_readers() -> frozenset[str]:
    """Public functions of the two env modules that take the variable name first."""
    names: set[str] = set()
    for module in _ENV_MODULES:
        for node in ast.parse(module.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                first = [*node.args.posonlyargs, *node.args.args][:1]
                if (first and first[0].arg == "name") or (
                    node.args.vararg and node.args.vararg.arg == "names"
                ):
                    names.add(node.name)
    return frozenset(names)


_READERS = _env_readers()


def _source_modules(*names: str) -> list[Path]:
    wanted = names or ("kit", "proxy", "voice", "daemon")
    return [path for name in wanted for path in _modules(ROOT / "packages" / name / "src")]


def _import_time_nodes(node: ast.AST) -> list[ast.AST]:
    """Return the nodes that run when a module loads, skipping function and lambda bodies.

    A function's decorators and default values do run at import; its body and annotations
    do not (``from __future__ import annotations`` is on everywhere).
    """
    found: list[ast.AST] = []

    def visit(current: ast.AST) -> None:
        found.append(current)
        if isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            for expr in [
                *(current.decorator_list if not isinstance(current, ast.Lambda) else []),
                *current.args.defaults,
                *(d for d in current.args.kw_defaults if d is not None),
            ]:
                visit(expr)
            return
        for child in ast.iter_child_nodes(current):
            visit(child)

    visit(node)
    return found


def _setting_assignments(body: list[ast.stmt]) -> set[str]:
    # Names bound to a ``...Setting(...)`` at module level or in a class body, however nested.
    names: set[str] = set()
    for stmt in body:
        if (
            isinstance(stmt, ast.Assign | ast.AnnAssign)
            and isinstance(stmt.value, ast.Call)
            and _called_name(stmt.value).endswith("Setting")
        ):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
        elif isinstance(stmt, ast.ClassDef):
            names |= _setting_assignments(stmt.body)
    return names


def _reads_settings_at_import(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    os_names: set[str] = set()
    env_names: set[str] = set()
    readers = set(_READERS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                # ``import os.path`` binds ``os``; ``import os as host`` binds ``host``.
                if a.name == "os" or (a.name.startswith("os.") and a.asname is None):
                    os_names.add(a.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for a in node.names:
                if node.module == "os" and a.name in {"environ", "environb", "getenv", "getenvb"}:
                    env_names.add(a.asname or a.name)
                elif a.name in _READERS and a.asname:
                    readers.add(a.asname)
    setting_names = _setting_assignments(tree.body)
    lines: set[int] = set()
    for node in _import_time_nodes(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in os_names
            and node.attr.startswith(("environ", "getenv"))
        ):
            lines.add(node.lineno)
        if isinstance(node, ast.Attribute) and node.attr == "read":
            owner = node.value
            if (isinstance(owner, ast.Name) and owner.id in setting_names) or (
                isinstance(owner, ast.Attribute) and owner.attr in setting_names
            ):
                lines.add(node.lineno)
        if (isinstance(node, ast.Name) and node.id in env_names) or (
            isinstance(node, ast.Call) and _called_name(node) in readers
        ):
            lines.add(node.lineno)
    return sorted(lines)


def test_no_module_reads_the_environment_at_import() -> None:
    offenders = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in _source_modules()
        for line in _reads_settings_at_import(path)
    ]
    assert not offenders, (
        "read settings at startup (lifespan, CLI, from_env), never at import, so importing the "
        "package needs no key and no environment:\n" + "\n".join(offenders)
    )


def test_the_import_time_environment_scan_sees_module_level_reads_and_skips_function_bodies(
    tmp_path: Path,
) -> None:
    source = tmp_path / "mod.py"
    source.write_text(
        "import os\n"
        "from fish_audio_suite_voice.config.env import IntSetting, read_text\n"
        "LIMIT = IntSetting('FISH_X', 1)\n"
        "A = os.environ['FISH_A']\n"
        "B = read_text('FISH_B')\n"
        "C = LIMIT.read()\n"
        "def fine(x=os.getenv('FISH_D')):\n"
        "    return os.environ.get('FISH_E'), read_text('FISH_F'), LIMIT.read()\n"
        "class K:\n"
        "    value = os.getenv('FISH_G')\n",
        encoding="utf-8",
    )
    assert _reads_settings_at_import(source) == [4, 5, 6, 7, 10]


def test_the_import_time_scan_follows_aliases_lambda_defaults_and_class_settings(
    tmp_path: Path,
) -> None:
    assert {"read_raw", "read_text", "env_int"} <= _READERS
    source = tmp_path / "mod.py"
    source.write_text(
        "import os.path\n"
        "from fish_audio_suite_voice.config.env import IntSetting, read_raw as rr\n"
        "A = os.environ['FISH_A']\n"
        "B = rr('FISH_B')\n"
        "F = lambda x=rr('FISH_C'): rr('FISH_D')\n"
        "class K:\n"
        "    LIMIT = IntSetting('FISH_X', 1)\n"
        "    value = LIMIT.read()\n"
        "G = K.LIMIT.read()\n",
        encoding="utf-8",
    )
    assert _reads_settings_at_import(source) == [3, 4, 5, 8, 9]


def _kit_version() -> str:
    kit = tomllib.loads((ROOT / "packages" / "kit" / "pyproject.toml").read_text("utf-8"))
    return kit["project"]["version"]


def test_no_deprecation_shims_before_1_0() -> None:
    """Before 1.0.0 a rename or removal is outright: no warning, alias or old name stays."""
    if int(_kit_version().split(".")[0]) >= 1:
        pytest.skip("the pre-1.0 no-shim rule ends at 1.0.0")
    banned = {"DeprecationWarning", "PendingDeprecationWarning", "FutureWarning", "deprecated"}
    offenders: list[str] = []
    for path in _source_modules():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
            if isinstance(node, ast.Name | ast.Attribute) and name in banned:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} uses {name}")
    assert not offenders, (
        "before 1.0.0 rename or remove a public name outright; no deprecation shims:"
        "\n" + "\n".join(offenders)
    )


def _scripts(name: str) -> object:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_proxy_voice_and_the_daemon_pin_the_current_kit_minor() -> None:
    """Fix with ``just release-prep``: it moves the kit range with the version."""
    expected = _scripts("release_prep").kit_range(_kit_version())  # type: ignore[attr-defined]
    for name in ("proxy", "voice", "daemon"):
        path = ROOT / "packages" / name / "pyproject.toml"
        deps = tomllib.loads(path.read_text(encoding="utf-8"))["project"]["dependencies"]
        pins = [d.replace(" ", "") for d in deps if d.startswith("fish-audio-suite-kit")]
        assert pins == [f"fish-audio-suite-kit{expected}"], (
            f"{path.relative_to(ROOT)} must require fish-audio-suite-kit{expected}, found {pins}"
        )


def test_the_daemon_pins_the_current_voice_minor() -> None:
    """Fix with ``just release-prep``: it moves the voice range the daemon needs with the version."""
    expected = _scripts("release_prep").kit_range(_kit_version())  # type: ignore[attr-defined]
    path = ROOT / "packages" / "daemon" / "pyproject.toml"
    deps = tomllib.loads(path.read_text(encoding="utf-8"))["project"]["dependencies"]
    pins = [d.replace(" ", "") for d in deps if d.startswith("fish-audio-suite-voice")]
    assert len(pins) == 1
    assert pins[0].endswith(expected), f"{path.relative_to(ROOT)} must require voice{expected}"


def test_the_workspace_has_exactly_four_distributions() -> None:
    """The workspace ships four distributions, never a fifth, and none declares an OTel SDK."""
    names: set[str] = set()
    otel: list[str] = []
    members = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"][
        "workspace"
    ]["members"]
    for path in sorted(p for m in members for p in ROOT.glob(f"{m}/pyproject.toml")):
        project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        names.add(project["name"])
        requirements = [
            *project.get("dependencies", []),
            *(r for extra in project.get("optional-dependencies", {}).values() for r in extra),
        ]
        otel += [
            f"{path.relative_to(ROOT)}: {r}"
            for r in requirements
            if r.lower().startswith("opentelemetry")
        ]
    assert names == {
        "fish-audio-suite-kit",
        "fish-audio-suite-proxy",
        "fish-audio-suite-voice",
        "fish-audio-suite-daemon",
    }, f"the workspace ships exactly kit, proxy, voice and the daemon; found {sorted(names)}"
    assert not otel, "no package declares an OpenTelemetry dependency:\n" + "\n".join(otel)


# One source module stays readable in one sitting; split by seam before it passes this.
MAX_MODULE_LINES = 1600


def test_no_source_module_is_over_1600_lines() -> None:
    offenders = [
        f"{path.relative_to(ROOT)} has {count} lines"
        for path in _source_modules()
        if (count := len(path.read_text(encoding="utf-8").splitlines())) > MAX_MODULE_LINES
    ]
    assert not offenders, f"split a module over {MAX_MODULE_LINES} lines along a seam:\n" + (
        "\n".join(offenders)
    )


_VOICE_NAMES = frozenset({"voice_id", "reference_id", "fish_voice_id"})


def _is_no_default(value: ast.expr | None) -> bool:
    if value is None:
        return True
    if isinstance(value, ast.Constant):
        return value.value is None or value.value == ""
    if isinstance(value, ast.Call) and _called_name(value) == "field":
        return all(
            _is_no_default(k.value) for k in value.keywords if k.arg == "default"
        ) and not any(k.arg == "default_factory" for k in value.keywords)
    return False


def _voice_id_defaults(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    strings: dict[str, str] = {}
    for stmt in tree.body:
        # ``NAME = "..."`` and ``NAME: Final = "..."`` both name the variable.
        if isinstance(stmt, ast.Assign | ast.AnnAssign) and (
            isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)
        ):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            strings.update({t.id: stmt.value.value for t in targets if isinstance(t, ast.Name)})
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            args = node.args
            positional = [*args.posonlyargs, *args.args]
            pairs = list(zip(reversed(positional), reversed(args.defaults), strict=False))
            pairs += [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)]
            found += [
                f"{node.lineno} parameter {a.arg}"
                for a, d in pairs
                if a.arg in _VOICE_NAMES and not _is_no_default(d)
            ]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in _VOICE_NAMES and not _is_no_default(node.value):
                found.append(f"{node.lineno} field {node.target.id}")
        elif isinstance(node, ast.Call) and (
            node.args or any(k.arg == "name" for k in node.keywords)
        ):
            first = (
                node.args[0]
                if node.args
                else next(k.value for k in node.keywords if k.arg == "name")
            )
            env = (
                first.value
                if isinstance(first, ast.Constant)
                else strings.get(first.id if isinstance(first, ast.Name) else "")
            )
            if env == "FISH_VOICE_ID" and _called_name(node) in _READERS:
                default = (
                    node.args[1]
                    if len(node.args) > 1
                    else next((k.value for k in node.keywords if k.arg == "default"), None)
                )
                if not _is_no_default(default):
                    found.append(f"{node.lineno} FISH_VOICE_ID read with a default")
    return found


def test_no_voice_id_has_a_default() -> None:
    offenders = [
        f"{path.relative_to(ROOT)}:{where}"
        for path in _source_modules()
        for where in _voice_id_defaults(path)
    ]
    assert not offenders, (
        "a voice id has no default (None or empty means none; the user must choose one):\n"
        + "\n".join(offenders)
    )


def test_the_voice_id_scan_flags_a_default_and_allows_none(tmp_path: Path) -> None:
    source = tmp_path / "mod.py"
    source.write_text(
        "def ok(voice_id=None, *, reference_id: str | None = None): ...\n"
        "def bad(voice_id='abc'): ...\n"
        "class C:\n"
        "    fish_voice_id: str = 'abc'\n"
        "    other: str = 'x'\n",
        encoding="utf-8",
    )
    assert _voice_id_defaults(source) == ["2 parameter voice_id", "4 field fish_voice_id"]


def test_the_voice_id_scan_sees_default_factories_keyword_reads_and_named_constants(
    tmp_path: Path,
) -> None:
    source = tmp_path / "mod.py"
    source.write_text(
        "from typing import Final\n"
        "from dataclasses import field\n"
        "VAR: Final = 'FISH_VOICE_ID'\n"
        "class C:\n"
        "    voice_id: str = field(default_factory=lambda: 'abc')\n"
        "a = read_text(name='FISH_VOICE_ID', default='abc')\n"
        "b = read_text(VAR, 'abc')\n"
        "c = read_text(VAR)\n",
        encoding="utf-8",
    )
    assert _voice_id_defaults(source) == [
        "5 field voice_id",
        "6 FISH_VOICE_ID read with a default",
        "7 FISH_VOICE_ID read with a default",
    ]


_CANCEL_NAMES = frozenset({"BaseException", "CancelledError", "KeyboardInterrupt"})


def _names_in(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    return {
        n.id if isinstance(n, ast.Name) else n.attr
        for n in ast.walk(node)
        if isinstance(n, ast.Name | ast.Attribute)
    }


# Where a handler or suppress() may end a cancellation, each with how many such sites the
# function holds and why it is safe: the process boundary (Ctrl+C becomes the exit line), a
# reap of a task this code itself cancelled, or the code's own cancel turned into a quiet
# result. Anything else must re-raise. Keyed by (package/file, function); a second site in
# an allowlisted function fails, and a new entry needs a reason here.
_CANCEL_ALLOWED: dict[tuple[str, str], tuple[int, str]] = {
    ("daemon/cli.py", "_tail"): (1, "process boundary: Ctrl+C is how a foreground tail ends"),
    ("voice/cli/main.py", "main"): (1, "process boundary: Ctrl+C prints the quit line"),
    ("voice/cli/main.py", "_record_room_tone"): (
        1,
        "process boundary: Ctrl+C prints the quit line",
    ),
    ("voice/cli/main.py", "_run_session"): (
        2,
        "process boundary: Ctrl+C or a stray cancel ends the run",
    ),
    ("voice/llm/client.py", "_Backend.aclose"): (
        2,
        "reaps the warm-up tasks aclose itself just cancelled",
    ),
    ("voice/llm/speculate.py", "Speculation._fill"): (
        1,
        "a thrown-away or flag-stopped stream just ends",
    ),
    ("voice/tts/speaker.py", "FishSpeaker._run_on_thread"): (
        1,
        "a cancelled turn is a quiet result",
    ),
}


def _package_path(path: Path) -> str:
    package = path.relative_to(ROOT / "packages").parts[0]
    return f"{package}/{path.relative_to(next(p for p in path.parents if p.parent.name == 'src')).as_posix()}"


def _own_level(statements: list[ast.stmt]) -> list[ast.AST]:
    """Return the nodes of a block, not entering a nested function, lambda or class."""
    found: list[ast.AST] = []

    def visit(node: ast.AST) -> None:
        found.append(node)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for statement in statements:
        visit(statement)
    return found


# The one wrapper a handler may return the caught exception in: tts/turn.py's _guarded.
_HANDOFF_WRAPPER = "_Escaped"


def _passes_the_cancel_on(handler: ast.ExceptHandler) -> bool:
    """Say whether a handler re-raises, or hands the caught exception back to its caller.

    A bare ``raise`` or ``raise <the caught name>`` counts, also under an ``if``. A new
    exception does not, and neither does a raise in a nested function. A handler that
    ends in ``return _Escaped(<the caught name>)`` hands it on, as ``tts.turn._guarded`` does;
    no other wrapper counts.
    """
    nodes = _own_level(handler.body)
    for node in nodes:
        if isinstance(node, ast.Raise) and (
            node.exc is None or (isinstance(node.exc, ast.Name) and node.exc.id == handler.name)
        ):
            return True
    last = handler.body[-1]
    return bool(
        handler.name
        and isinstance(last, ast.Return)
        and isinstance(last.value, ast.Call)
        and _called_name(last.value) == _HANDOFF_WRAPPER
        and any(isinstance(a, ast.Name) and a.id == handler.name for a in last.value.args)
    )


def _swallowed_cancellations(path: Path) -> list[str]:
    """Return ``line what in function`` for each place that can swallow a cancellation whole.

    Follows ``from asyncio import CancelledError as CE`` and a module-level tuple of
    exception names, and flags a bare ``except:``.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    aliases: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.asname and alias.name in _CANCEL_NAMES:
                    aliases[alias.asname] = {alias.name}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(
            stmt.value, ast.Tuple | ast.Name | ast.Attribute
        ):
            hit = _names_in(stmt.value)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    aliases[target.id] = hit

    def caught(node: ast.AST | None) -> list[str]:
        # Follow tuple -> alias -> CancelledError to the end, however long the chain.
        names = _names_in(node)
        pending = list(names)
        while pending:
            for n in aliases.get(pending.pop(), ()):
                if n not in names:
                    names.add(n)
                    pending.append(n)
        return sorted(_CANCEL_NAMES & names)

    found: list[str] = []

    def walk(node: ast.AST, scope: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = f"{scope}.{node.name}" if scope else node.name
        if isinstance(node, ast.Call) and _called_name(node) == "suppress":
            hit = sorted({n for a in node.args for n in caught(a)})
            if hit:
                found.append(f"{node.lineno} suppress({', '.join(hit)}) in {scope}")
        if isinstance(node, ast.ExceptHandler) and not _passes_the_cancel_on(node):
            hit = caught(node.type) if node.type is not None else ["bare except"]
            if hit:
                what = "except:" if node.type is None else f"except {', '.join(hit)}"
                found.append(f"{node.lineno} {what} without a raise in {scope}")
        for child in ast.iter_child_nodes(node):
            walk(child, scope)

    walk(tree, "")
    return found


def _all_swallows() -> Counter[tuple[str, str]]:
    sites: Counter[tuple[str, str]] = Counter()
    for path in _source_modules():
        for where in _swallowed_cancellations(path):
            sites[(_package_path(path), where.rsplit(" in ", 1)[1])] += 1
    return sites


def test_cancellation_is_never_swallowed_wholesale() -> None:
    """Catching ``BaseException`` or ``CancelledError`` must re-raise, or be in the allowlist."""
    sites = _all_swallows()
    offenders = [
        f"{where[0]} in {where[1]}: {count} site(s), allowed {_CANCEL_ALLOWED.get(where, (0,))[0]}"
        for where, count in sorted(sites.items())
        if count != _CANCEL_ALLOWED.get(where, (0,))[0]
    ]
    assert not offenders, (
        "re-raise a cancellation, or reap only a task you cancelled yourself; if this is a "
        "process boundary, add it to _CANCEL_ALLOWED in tests/test_repo_rules.py with a count "
        "and a reason:\n" + "\n".join(offenders)
    )


def test_every_cancellation_allowlist_entry_is_still_needed() -> None:
    sites = _all_swallows()
    assert set(_CANCEL_ALLOWED) <= set(sites), (
        f"remove from _CANCEL_ALLOWED: {sorted(set(_CANCEL_ALLOWED) - set(sites))}"
    )


def test_the_cancellation_scan_flags_suppress_and_a_handler_that_does_not_reraise(
    tmp_path: Path,
) -> None:
    source = tmp_path / "mod.py"
    source.write_text(
        "import contextlib\n"
        "from asyncio import CancelledError as CE\n"
        "import asyncio as aio\n"
        "_BASE = aio.CancelledError\n"
        "_INNER = (OSError, _BASE)\n"
        "_STOP = (ValueError, _INNER)\n"
        "async def a(t):\n"
        "    with contextlib.suppress(BaseException):\n"
        "        await t\n"
        "async def b(t):\n"
        "    try:\n"
        "        await t\n"
        "    except asyncio.CancelledError:\n"
        "        pass\n"
        "async def c(t):\n"
        "    try:\n"
        "        await t\n"
        "    except BaseException:\n"
        "        cleanup()\n"
        "        raise\n"
        "async def d(t):\n"
        "    with contextlib.suppress(Exception):\n"
        "        await t\n"
        "async def bare(t):\n"
        "    try:\n"
        "        await t\n"
        "    except:\n"
        "        pass\n"
        "async def aliased(t):\n"
        "    try:\n"
        "        await t\n"
        "    except CE:\n"
        "        pass\n"
        "async def starred(t):\n"
        "    with contextlib.suppress(*_STOP):\n"
        "        await t\n"
        "async def new_error(t):\n"
        "    try:\n"
        "        await t\n"
        "    except BaseException:\n"
        "        raise RuntimeError('x')\n"
        "async def nested_raise(t):\n"
        "    try:\n"
        "        await t\n"
        "    except BaseException:\n"
        "        def later():\n"
        "            raise\n"
        "async def gated(t):\n"
        "    try:\n"
        "        await t\n"
        "    except BaseException as exc:\n"
        "        if not own(exc):\n"
        "            raise\n"
        "async def named(t):\n"
        "    try:\n"
        "        await t\n"
        "    except BaseException as exc:\n"
        "        raise exc\n"
        "async def handed_back(t):\n"
        "    try:\n"
        "        await t\n"
        "    except KeyboardInterrupt as exc:\n"
        "        return _Escaped(exc)\n"
        "async def wrong_wrapper(t):\n"
        "    try:\n"
        "        await t\n"
        "    except KeyboardInterrupt as exc:\n"
        "        return log(exc)\n",
        encoding="utf-8",
    )
    assert _swallowed_cancellations(source) == [
        "8 suppress(BaseException) in a",
        "13 except CancelledError without a raise in b",
        "27 except: without a raise in bare",
        "32 except CancelledError without a raise in aliased",
        "35 suppress(CancelledError) in starred",
        "40 except BaseException without a raise in new_error",
        "45 except BaseException without a raise in nested_raise",
        "67 except KeyboardInterrupt without a raise in wrong_wrapper",
    ]


_RE_FUNCTIONS = frozenset(
    {"compile", "sub", "subn", "search", "match", "fullmatch", "findall", "finditer", "split"}
)
_MIN_PATTERN = 8


def _squash(text: str) -> str:
    return " ".join(text.split())


def _is_verbose(call: ast.Call, pattern: str) -> bool:
    # Whitespace is insignificant only under re.VERBOSE / re.X or an inline (?x).
    flags = [*call.args[1:], *(k.value for k in call.keywords if k.arg == "flags")]
    named = {
        n.attr if isinstance(n, ast.Attribute) else getattr(n, "id", "")
        for f in flags
        for n in ast.walk(f)
    }
    return bool(named & {"VERBOSE", "X"}) or re.match(r"\(\?[a-wyzA-Z]*x", pattern) is not None


def _regex_patterns(path: Path) -> tuple[set[str], set[str]]:
    """Return ``(exact, verbose)``: patterns to compare as written, and whitespace-folded ones.

    A pattern held in a module-level string constant and passed to ``re.*`` by name counts.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    constants = {
        t.id: stmt.value.value
        for stmt in tree.body
        if isinstance(stmt, ast.Assign | ast.AnnAssign)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
        for t in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
        if isinstance(t, ast.Name)
    }
    exact: set[str] = set()
    verbose: set[str] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "re"
            and node.func.attr in _RE_FUNCTIONS
            and node.args
        ):
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            pattern = first.value
        elif isinstance(first, ast.Name) and first.id in constants:
            pattern = constants[first.id]
        else:
            continue
        if _is_verbose(node, pattern):
            if len(squashed := _squash(pattern)) >= _MIN_PATTERN:
                verbose.add(squashed)
        elif len(pattern) >= _MIN_PATTERN:
            exact.add(pattern)
    return exact, verbose


def _string_literals(path: Path) -> dict[str, int]:
    return {
        node.value: node.lineno
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def _copied(literal: str, exact: set[str], verbose: set[str]) -> bool:
    return literal in exact or _squash(literal) in verbose


def test_no_kit_regex_is_copied() -> None:
    """Text, cue, scrub and error logic lives in kit; proxy and voice import it, never copy it."""
    kit_exact: set[str] = set()
    kit_verbose: set[str] = set()
    for path in _source_modules("kit"):
        exact, verbose = _regex_patterns(path)
        kit_exact |= exact
        kit_verbose |= verbose
    offenders = [
        f"{path.relative_to(ROOT)}:{line} copies a kit regex: {literal}"
        for path in _source_modules("proxy", "voice", "daemon")
        for literal, line in _string_literals(path).items()
        if _copied(literal, kit_exact, kit_verbose)
    ]
    assert not offenders, "import the kit function instead of copying its pattern:\n" + "\n".join(
        offenders
    )


def test_the_regex_copy_scan_folds_whitespace_only_for_verbose_and_follows_constants(
    tmp_path: Path,
) -> None:
    kit = tmp_path / "kit.py"
    kit.write_text(
        "import re\n"
        "A = re.compile(r'(?:foo|bar)\\s+\\d+  baz')\n"
        "B = re.compile('ab')\n"
        "V = re.compile(r'one  two   three', re.I | re.VERBOSE)\n"
        "NAMED = r'(?:left|right)\\s+edge'\n"
        "C = re.compile(NAMED)\n",
        encoding="utf-8",
    )
    exact, verbose = _regex_patterns(kit)
    assert exact == {r"(?:foo|bar)\s+\d+  baz", r"(?:left|right)\s+edge"}
    assert verbose == {"one two three"}
    assert not _copied(r"(?:foo|bar)\s+\d+ baz", exact, verbose)
    assert _copied(r"(?:foo|bar)\s+\d+  baz", exact, verbose)
    assert _copied("one   two three", exact, verbose)
    assert _copied(r"(?:left|right)\s+edge", exact, verbose)
    assert not _copied("ab", exact, verbose)
