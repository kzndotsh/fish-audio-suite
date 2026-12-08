"""The docs point only at things that exist: links, anchors, repo paths and voice modules.

Agents follow these pointers literally, and a stale one fails silently. Each failure names the
document and the line, so the fix is one edit there.
"""

from __future__ import annotations

import ast
import json
import re
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / "packages" / "voice" / "src" / "fish_audio_suite_voice"
# CHANGELOG.md is history: it names files and modules that no longer exist, on purpose.
_HISTORY = {"CHANGELOG.md"}


def _vendored() -> set[Path]:
    """Skills synced from upstream by the Skills workflow: their text is upstream's to fix."""
    lock = ROOT / "skills-lock.json"
    if not lock.is_file():
        return set()
    names: dict[str, object] = json.loads(lock.read_text(encoding="utf-8"))["skills"]
    return {p for name in names for p in (ROOT / ".agents" / "skills" / name).rglob("*.md")}


def _docs() -> list[Path]:
    found = {
        *ROOT.glob("*.md"),
        *ROOT.glob("docs/**/*.md"),
        *ROOT.glob(".agents/**/*.md"),
        *ROOT.glob("packages/*/README.md"),
        ROOT / "scripts" / "README.md",
        ROOT / "examples" / "README.md",
    }
    skipped = {ROOT / n for n in _HISTORY} | _vendored()
    return sorted(p for p in found if p.is_file() and p not in skipped)


def _prose(path: Path) -> list[tuple[int, str]]:
    """Return ``(line number, text)`` for each line of a doc outside a fenced code block."""
    lines: list[tuple[int, str]] = []
    fenced = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        elif not fenced:
            lines.append((number, line))
    return lines


def _where(path: Path, number: int) -> str:
    return f"{path.relative_to(ROOT)}:{number}"


def _slug(heading: str) -> str:
    """Return GitHub's anchor for a heading: lower case, no punctuation, spaces as hyphens."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"[`*_~]", lambda m: "_" if m.group() == "_" else "", text).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


@cache
def _anchors(path: Path) -> frozenset[str]:
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    for _, line in _prose(path):
        match = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if match:
            slug = _slug(match[1])
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            anchors.add(slug if count == 0 else f"{slug}-{count}")
    return frozenset(anchors)


_LINK = re.compile(r"\]\(\s*<?([^)\s>]*)>?(?:\s+\"[^\"]*\")?\s*\)")


def _broken_links(path: Path) -> list[str]:
    problems: list[str] = []
    for number, line in _prose(path):
        for target in _LINK.findall(line):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target):
                continue
            file_part, _, anchor = target.partition("#")
            if not file_part and not anchor:
                continue
            resolved = (
                path
                if not file_part
                else (
                    (ROOT / file_part.lstrip("/"))
                    if file_part.startswith("/")
                    else path.parent / file_part
                ).resolve()
            )
            where = _where(path, number)
            if not resolved.exists():
                problems.append(f"{where} links to {target}, which does not exist")
            elif anchor and resolved.suffix == ".md" and anchor.lower() not in _anchors(resolved):
                problems.append(f"{where} links to {target}, but that file has no such heading")
    return problems


def test_every_relative_link_in_the_docs_resolves() -> None:
    """Relative links, and the ``#heading`` they name in a Markdown target, must resolve."""
    problems = [problem for doc in _docs() for problem in _broken_links(doc)]
    assert not problems, "fix or remove these links:\n" + "\n".join(problems)


def test_the_github_heading_slug_follows_github() -> None:
    assert _slug("Invariants (the rules)") == "invariants-the-rules"
    assert _slug("`FISH_API_KEY` & friends") == "fish_api_key--friends"
    assert _slug("9. Invariants") == "9-invariants"
    assert _slug("[Linked](x.md) heading") == "linked-heading"


_PATH = re.compile(r"^[A-Za-z0-9_.<>*{}\[\]/-]+\.(?:py|md|toml|ya?ml|json)$")
_BACKTICKED = re.compile(r"`([^`\n]+)`")
# Paths a doc names that are not in a checkout: build output, local scratch, the user's home.
_NOT_TRACKED = ("tmp/", "dist/", ".venv/", "build/", "~/", "$", "/", "site-packages/")


def _roots_for(doc: Path) -> list[Path]:
    packages = sorted((ROOT / "packages").glob("*"))
    return [
        ROOT,
        doc.parent,
        *packages,
        *(p / "src" for p in packages),
        *(src for p in packages for src in (p / "src").glob("*") if src.is_dir()),
    ]


def _path_exists(doc: Path, token: str) -> bool:
    pattern = re.sub(r"<[^>]*>|\{[^}]*\}|\[[^\]]*\]", "*", token)
    for base in _roots_for(doc):
        if "*" in pattern:
            if any(base.glob(pattern)):
                return True
        elif (base / pattern).exists():
            return True
    return False


def _missing_paths(path: Path) -> list[str]:
    problems: list[str] = []
    for number, line in _prose(path):
        for token in _BACKTICKED.findall(line):
            if "/" not in token or token.startswith(_NOT_TRACKED) or not _PATH.match(token):
                continue
            if not _path_exists(path, token):
                problems.append(f"{_where(path, number)} names `{token}`, which is not in the repo")
    return problems


def test_every_backticked_repo_path_in_the_docs_exists() -> None:
    """A backticked path ending ``.py``, ``.md``, ``.toml``, ``.yml`` or ``.json`` is real."""
    problems = [problem for doc in _docs() for problem in _missing_paths(doc)]
    assert not problems, "fix or remove these paths:\n" + "\n".join(problems)


def _bound_here(body: list[ast.stmt]) -> dict[str, ast.ClassDef | None]:
    """Return the names a block binds, each with its class when it is one (else None)."""
    names: dict[str, ast.ClassDef | None] = {}
    for stmt in body:
        if isinstance(stmt, ast.ClassDef):
            names[stmt.name] = stmt
        elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            names[stmt.name] = None
        elif isinstance(stmt, ast.TypeAlias):
            names.update({n.id: None for n in ast.walk(stmt.name) if isinstance(n, ast.Name)})
        elif isinstance(stmt, ast.Assign | ast.AnnAssign | ast.AugAssign):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            names.update(
                {n.id: None for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
            )
        elif isinstance(stmt, ast.ImportFrom | ast.Import):
            names.update({(a.asname or a.name).split(".")[0]: None for a in stmt.names})
        elif isinstance(stmt, ast.If | ast.Try | ast.With):
            # A guarded definition still binds at this scope.
            inner = [*stmt.body, *getattr(stmt, "orelse", []), *getattr(stmt, "finalbody", [])]
            inner += [h_stmt for h in getattr(stmt, "handlers", []) for h_stmt in h.body]
            names.update(_bound_here(inner))
    return names


@cache
def _module_tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _defined_names(path: Path) -> frozenset[str]:
    return frozenset(_bound_here(_module_tree(path).body))


def _resolves(path: Path, parts: list[str]) -> str | None:
    """Return the first dotted part that its own scope lacks: module, then class, then attributes.

    A name that is not a class ends the walk, because what it holds is not known statically.
    """
    scope: dict[str, ast.ClassDef | None] = _bound_here(_module_tree(path).body)
    for part in parts:
        if part not in scope:
            return part
        cls = scope[part]
        if cls is None:
            return None
        scope = _bound_here(cls.body)
        # ``self.x = ...`` in a method is an attribute of the class.
        scope.update(
            {
                n.attr: None
                for n in ast.walk(cls)
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
            }
        )
    return None


_MODULE_REF = re.compile(r"^([a-z_]+)\.([a-z_]+)((?:\.[A-Za-z_]+)*)$")


def _voice_module_problem(ref: str) -> str | None:
    match = _MODULE_REF.match(ref)
    if match is None or not (VOICE / match[1]).is_dir():
        return None
    package, name, rest = match[1], match[2], [p for p in match[3].split(".") if p]
    module = VOICE / package / f"{name}.py"
    if not module.exists():
        init = VOICE / package / "__init__.py"
        if init.exists() and name in _defined_names(init):
            return None
        return f"{package}.{name} is not a voice module"
    missing = _resolves(module, rest)
    return f"{ref}: {missing} is not defined in {package}/{name}.py" if missing else None


def test_every_backticked_module_in_the_architecture_doc_exists() -> None:
    """``tts.duck`` and ``session.cancel.reap`` name a voice module and, after it, a name in it."""
    doc = ROOT / "docs" / "ARCHITECTURE.md"
    problems = [
        f"{_where(doc, number)} names `{token}`: {problem}"
        for number, line in _prose(doc)
        for token in _BACKTICKED.findall(line)
        if (problem := _voice_module_problem(token))
    ]
    assert not problems, "fix or remove these module names:\n" + "\n".join(problems)


def test_the_module_check_finds_a_missing_module_and_a_missing_name() -> None:
    assert _voice_module_problem("tts.playback") is None
    assert _voice_module_problem("tts.no_such_module") is not None
    assert _voice_module_problem("session.cancel.no_such_name") is not None
    assert _voice_module_problem("not_a_package.thing") is None


def test_a_dotted_name_resolves_inside_its_own_class(tmp_path: Path) -> None:
    source = tmp_path / "mod.py"
    source.write_text(
        "class A:\n    def run(self): ...\nclass B:\n    def other(self): ...\ndef free(): ...\n",
        encoding="utf-8",
    )
    assert _resolves(source, ["A", "run"]) is None
    assert _resolves(source, ["A", "other"]) == "other"  # B's method, not A's
    assert _resolves(source, ["run"]) == "run"  # a method is not a module-level name
    assert _resolves(source, ["free", "anything"]) is None


def test_vendored_skills_are_left_to_their_upstream() -> None:
    vendored = _vendored()
    assert ROOT / ".agents" / "skills" / "fish-audio-sdk" / "SKILL.md" in vendored
    assert ROOT / ".agents" / "skills" / "finalize" / "SKILL.md" in _docs()
    assert not vendored & set(_docs())
