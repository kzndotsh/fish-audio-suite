"""Holding phrases: a short line, in the reply's voice, while Claude works in silence.

Claude Code can run tools for a long while without saying anything, and someone who is
listening rather than watching hears nothing but silence. The plugin's ``PreToolUse`` hook
tells the daemon which tool is running and on what. Once no speech has been heard for
``FIRST_S``, the daemon says what is going on ("One sec, reading engine.py."), and on a long
wait it says so again, less often each time ("Still running the tests.").

The phrases are never part of the conversation: Claude does not see them. The same wording is
never used twice in a row, and the waits between phrases grow, so a long turn is not narrated
tool by tool.
"""

from __future__ import annotations

import os
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
from typing import Final, cast

__all__ = [
    "FIRST_S",
    "MAX_GAP_S",
    "Activity",
    "HoldingTimer",
    "PhrasePicker",
    "describe",
    "tool_input_summary",
]

FIRST_S: Final = 4.0
"""Seconds of silence in a turn before the first holding phrase."""
NEXT_S: Final = 30.0
"""Seconds of silence after a holding phrase before the next one; it doubles each time."""
MAX_GAP_S: Final = 90.0
"""The longest wait between two holding phrases of one turn."""
TURN_IDLE_S: Final = 600.0
MAX_PHRASES: Final = 3  # a turn says no more, so a lost end cannot talk on for long
"""A turn with no new tool for this long is over, in case its end never arrived."""
_MAX_ENDED: Final = 1000
_MAX_TARGET: Final = 40
_INPUT_KEYS: Final = (
    "file_path",
    "notebook_path",
    "path",
    "command",
    "pattern",
    "query",
    "url",
    "description",
)
"""The tool input fields a phrase can use; the rest of the input is never sent."""
_MAX_INPUT_CHARS: Final = 300

# Each pattern is matched at the start of one command of a line ("cd x && uv run pytest"), so
# words inside arguments ("git commit -m 'make it faster'") do not count.
_RUNNER = r"((uv|poetry|pdm|hatch) run |python3? -m |npx |bunx |uvx )?"
_TESTS = re.compile(
    _RUNNER + r"(pytest|vitest|jest|unittest|tox|nox|cargo test|go test|"
    r"(npm|pnpm|yarn|bun|just) (run )?test)\b"
)
_BUILD = re.compile(
    _RUNNER + r"(make|cargo build|tsc|vite build|(npm|pnpm|yarn|bun) (run )?build|uv build)\b"
)
_INSTALL = re.compile(
    r"(pip3? install|uv (sync|add|pip)|(npm|pnpm|yarn|bun) (i|install|add)|cargo add)\b"
)
_LINT = re.compile(
    _RUNNER
    + r"(ruff|mypy|pyright|basedpyright|eslint|biome|prettier|cargo clippy|just (lint|check))\b"
)
_GIT = re.compile(r"(git|gh)\b")
_COMMANDS = re.compile(r"\s*(?:&&|\|\||[;|\n])\s*")
_PLAIN = re.compile(r"^[\w][\w .:/-]*$")


@dataclass(frozen=True, slots=True)
class Activity:
    """What Claude is doing: a ``kind`` of work and, when it can be said, its ``target``."""

    kind: str
    target: str | None = None


def _short(text: object) -> str | None:
    """Return ``text`` as something that can be said, or None for regexes, globs and long text."""
    if not isinstance(text, str):
        return None
    text = " ".join(text.split())
    if not text or len(text) > _MAX_TARGET or not _PLAIN.match(text):
        return None
    return text


def _file_name(path: object) -> str | None:
    if not isinstance(path, str) or not path.strip():
        return None
    name = (PureWindowsPath if "\\" in path else PurePosixPath)(path.strip()).name
    return _short(name)


def _command_kind(command: str) -> str:
    parts = [part.strip() for part in _COMMANDS.split(command) if part.strip()]
    for kind, pattern in (
        ("test", _TESTS),
        ("lint", _LINT),
        ("build", _BUILD),
        ("install", _INSTALL),
        ("git", _GIT),
    ):
        if any(pattern.match(part) for part in parts):
            return kind
    return "run"


def describe(tool: str, tool_input: Mapping[str, object] | None = None) -> Activity | None:
    """Say what a tool call is doing, for a holding phrase.

    Parameters
    ----------
    tool : str
        The tool's name, as Claude Code's hooks give it (``Read``, ``Bash``, ``mcp__x__y``).
    tool_input : Mapping or None, optional
        The tool's input. Only file paths, commands, patterns, queries and URLs are read.

    Returns
    -------
    Activity or None
        None for the voice plugin's own tools, which speak for themselves.
    """
    data = tool_input or {}
    name = tool.strip()
    lowered = name.lower()
    if lowered.startswith("mcp__") and "fish" in lowered and "voice" in lowered:
        return None
    if name in ("Read", "NotebookRead"):
        return Activity("read", _file_name(data.get("file_path") or data.get("notebook_path")))
    if name in ("Edit", "MultiEdit", "Write", "NotebookEdit"):
        return Activity("edit", _file_name(data.get("file_path") or data.get("notebook_path")))
    if name in ("Bash", "PowerShell"):
        command = data.get("command")
        return Activity(_command_kind(command if isinstance(command, str) else ""))
    if name in ("Grep", "Glob", "LS"):
        return Activity("search", _short(data.get("pattern")))
    if name == "WebSearch":
        return Activity("web", _short(data.get("query")))
    if name == "WebFetch":
        url = data.get("url")
        host = re.sub(r"^\w+://", "", url).split("/", 1)[0] if isinstance(url, str) else None
        return Activity("web", _short(host.removeprefix("www.")) if host else None)
    if name in ("Task", "Agent"):
        return Activity("agent", _short(data.get("description")))
    if name in ("TodoWrite", "TaskCreate", "TaskUpdate", "EnterPlanMode", "ExitPlanMode"):
        return Activity("plan")
    return Activity("work")


def tool_input_summary(tool_input: object) -> dict[str, str]:
    """Keep the few short text fields of a tool's input that ``describe`` reads.

    A hook sends this to the daemon instead of the whole input, which may hold a file's
    contents or a long command.
    """
    if not isinstance(tool_input, Mapping):
        return {}
    fields = cast("Mapping[str, object]", tool_input)
    kept: dict[str, str] = {}
    for key in _INPUT_KEYS:
        value = fields.get(key)
        if isinstance(value, str) and value.strip():
            # A path keeps its end, where the file name is; anything else keeps its start.
            path = key in ("file_path", "notebook_path", "path")
            kept[key] = value[-_MAX_INPUT_CHARS:] if path else value[:_MAX_INPUT_CHARS]
    return kept


# Each kind has wordings with its target ("t") and without (""). "still" wordings are for a
# wait that goes on after a phrase was said. {t} is the target.
_FIRST: Final[dict[str, dict[str, tuple[str, ...]]]] = {
    "read": {
        "t": ("One sec, reading {t}.", "Let me look at {t}.", "Checking {t}.", "Reading {t} now."),
        "": ("Let me read that.", "One sec, reading the file.", "Looking at the file now."),
    },
    "edit": {
        "t": ("Editing {t} now.", "Making the change to {t}.", "Updating {t}, one sec."),
        "": ("Making the change now.", "Editing the file, one sec.", "Writing that now."),
    },
    "test": {
        "": ("Running the tests.", "One sec, the tests are running.", "Let me run the tests."),
    },
    "lint": {
        "": ("Running the checks.", "One sec, checking the code.", "Running the linters now."),
    },
    "build": {
        "": ("Building it now.", "One sec, it's building.", "Running the build."),
    },
    "install": {
        "": ("Installing that, one sec.", "Getting the packages.", "Installing now."),
    },
    "git": {
        "": ("Checking git.", "One sec, looking at git.", "Looking at the history."),
    },
    "run": {
        "": ("Running a command, one sec.", "Let me run that.", "One moment, running something."),
    },
    "search": {
        "t": ("Searching for {t}.", "Looking for {t}.", "One sec, finding {t}."),
        "": ("Searching the code.", "Looking through the files.", "One sec, searching."),
    },
    "web": {
        "t": ("Looking up {t}.", "Checking {t} online.", "One sec, searching for {t}."),
        "": ("Looking that up.", "Checking the web, one sec.", "Searching online."),
    },
    "agent": {
        "t": ("Starting a helper on {t}.", "Handing off {t}, one sec."),
        "": ("Starting a helper, one sec.", "Handing part of this off.", "A helper is on it."),
    },
    "plan": {
        "": ("Planning the next steps.", "Sorting out the steps.", "One sec, making a plan."),
    },
    "work": {
        "": ("One sec.", "Give me a moment.", "Working on it.", "Just a moment."),
    },
}

_DOING: Final[dict[str, dict[str, str]]] = {
    "read": {"t": "reading {t}", "": "reading"},
    "edit": {"t": "editing {t}", "": "making the change"},
    "test": {"": "running the tests"},
    "lint": {"": "running the checks"},
    "build": {"": "building"},
    "install": {"": "installing"},
    "git": {"": "looking at git"},
    "run": {"": "running that"},
    "search": {"t": "looking for {t}", "": "searching"},
    "web": {"t": "looking up {t}", "": "looking that up"},
    "agent": {"t": "on {t}", "": "on it"},
    "plan": {"": "planning"},
    "work": {"": "working on it"},
}

_STILL: Final = (
    "Still {doing}.",
    "Still {doing}, hang on.",
    "Thanks for waiting, still {doing}.",
    "Almost there, still {doing}.",
)


@dataclass
class PhrasePicker:
    """Pick a holding phrase, never the wording used last time.

    Parameters
    ----------
    rng : random.Random, optional
        Where the choices come from. Tests pass a seeded one.
    """

    rng: random.Random = field(default_factory=random.Random)
    _last: str | None = None

    def pick(self, activity: Activity, level: int) -> str:
        """Return a phrase for ``activity``.

        Parameters
        ----------
        activity : Activity
            What is going on.
        level : int
            How many phrases this wait has had already: 0 for the first, which says what
            Claude is doing, and more for one that says it is still at it.

        Returns
        -------
        str
            The phrase, with the target filled in.
        """
        kind = activity.kind if activity.kind in _FIRST else "work"
        slot = "t" if activity.target and "t" in _FIRST[kind] else ""
        if level <= 0:
            wordings = _FIRST[kind][slot]
        else:
            doing = _DOING[kind][slot]
            wordings = tuple(still.format(doing=doing) for still in _STILL)
        choices = [w for w in wordings if w != self._last] or list(wordings)
        wording = self.rng.choice(choices)
        self._last = wording
        return wording.format(t=activity.target or "")


@dataclass
class _Turn:
    activity: Activity
    quiet_since: float
    last_tool: float  # monotonic, when its latest tool started
    started_at: float | None = None  # wall clock of its latest tool's hook, when known
    said: int = 0
    running: set[str] = field(default_factory=set)  # the tools started and not yet finished


def _seconds(env: Mapping[str, str], name: str, default: float) -> float:
    try:
        value = float(env.get(name, "").strip())
    except ValueError:
        return default
    return value if 0 < value < 86_400 else default


@dataclass
class HoldingTimer:
    """Decide when a holding phrase is due, from tool calls and from what is heard.

    Hooks run in the background, so their requests can arrive out of order. Each carries the
    wall-clock time its hook started (``at``): a tool that started before its session's turn
    ended starts nothing, and an end that came before the turn's latest tool ends nothing. A
    turn that has had no tool for ``idle_s`` is dropped, in case its end was lost.

    The timer is not thread-safe: the daemon calls it under its own lock.
    """

    first_s: float = FIRST_S
    next_s: float = NEXT_S
    max_gap_s: float = MAX_GAP_S
    idle_s: float = TURN_IDLE_S
    max_phrases: int = MAX_PHRASES
    enabled: bool = True
    _turns: dict[str, _Turn] = field(default_factory=dict)
    _ended: dict[str, float] = field(default_factory=dict)
    # (session, tool id) of tools whose end came before their start: hooks run in the background
    _finished: set[tuple[str, str]] = field(default_factory=set)
    _ended_all: float | None = None  # when a stop for every session came, wall clock

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> HoldingTimer:
        """Make a timer from ``FISH_VOICE_HOLDING_*``.

        ``FISH_VOICE_HOLDING_PHRASES`` set to ``off`` (or ``0``, ``false``, ``no``) turns the
        phrases off for every session; anything else, or unset, keeps them on.

        Each is seconds of silence: before a tool's first phrase, and before the next one
        (which then doubles, up to ``MAX_GAP_S`` or the next gap if longer). Unset, blank or
        not a positive number keeps the default.
        """
        env = os.environ if env is None else env
        first, after = (
            _seconds(env, "FISH_VOICE_HOLDING_FIRST_S", FIRST_S),
            _seconds(env, "FISH_VOICE_HOLDING_NEXT_S", NEXT_S),
        )
        flag = env.get("FISH_VOICE_HOLDING_PHRASES", "").strip().lower()
        return cls(
            first_s=first,
            next_s=after,
            max_gap_s=max(MAX_GAP_S, after),
            enabled=flag not in ("off", "0", "false", "no"),
        )

    def tool(
        self,
        session: str,
        activity: Activity,
        now: float,
        at: float | None = None,
        tool_id: str = "",
    ) -> bool:
        """Note that ``session`` started a tool (``tool_id``). Its quiet time starts now.

        A phrase is due only while a tool runs: the time Claude spends writing between tools
        is not a wait. Returns False, and changes nothing, for a tool whose hook started
        (``at``, wall clock) before the session's turn last ended.
        """
        ended = self._ended.get(session)
        if not self.enabled or (at is not None and ended is not None and at <= ended):
            return False
        if at is not None and self._ended_all is not None and at <= self._ended_all:
            return False
        turn = self._turns.get(session)
        if turn is None:
            turn = self._turns[session] = _Turn(activity, now, now, at)
        else:
            turn.activity, turn.last_tool = activity, now
            turn.quiet_since = max(turn.quiet_since, now)
            if at is not None:
                turn.started_at = max(at, turn.started_at or at)
        if (session, tool_id) in self._finished:  # its end came first
            self._finished.discard((session, tool_id))
        else:
            turn.running.add(tool_id)
        return True

    def running(self, session: str) -> bool:
        """Say whether a tool of ``session``'s turn is still running."""
        turn = self._turns.get(session)
        return turn is not None and bool(turn.running)

    def tool_done(self, session: str, now: float, tool_id: str = "") -> None:
        """Note that a tool of ``session`` finished: its quiet time ends with it."""
        turn = self._turns.get(session)
        if turn is not None and tool_id in turn.running:
            turn.running.discard(tool_id)
            turn.quiet_since = max(turn.quiet_since, now)
            return
        if len(self._finished) >= _MAX_ENDED:
            self._finished.clear()
        self._finished.add((session, tool_id))

    def done(self, session: str | None = None, at: float | None = None) -> None:
        """End the turn of ``session`` (all turns when None): it ended or was stopped.

        An end whose hook started (``at``) before the turn's latest tool did is from an
        earlier turn, and is ignored.
        """
        if session is None:
            self._turns.clear()
            if at is not None:
                self._ended_all = max(at, self._ended_all or at)
            return
        turn = self._turns.get(session)
        if (
            at is not None
            and turn is not None
            and turn.started_at is not None
            and at < turn.started_at
        ):
            return
        self._turns.pop(session, None)
        if at is not None:
            if len(self._ended) >= _MAX_ENDED:
                self._ended.clear()
            self._ended[session] = max(at, self._ended.get(session, at))

    def heard(self, now: float) -> None:
        """Note that something was said or heard, which ends every silence."""
        for turn in self._turns.values():
            turn.quiet_since = max(turn.quiet_since, now)

    def gap(self, said: int) -> float:
        """Seconds of silence before the phrase after ``said`` phrases."""
        if said == 0:
            return self.first_s
        return min(self.max_gap_s, self.next_s * 2 ** min(said - 1, 16))

    def due(self, now: float) -> tuple[str, Activity, int] | None:
        """Return the session, activity and level of a phrase that is due, or None."""
        for session in [s for s, t in self._turns.items() if now - t.last_tool >= self.idle_s]:
            del self._turns[session]
        for session, turn in self._turns.items():
            if turn.said >= self.max_phrases or not turn.running:
                continue
            if now - turn.quiet_since >= self.gap(turn.said):
                return session, turn.activity, turn.said
        return None

    def said(self, session: str, now: float) -> None:
        """Note that a phrase was said (or skipped) for ``session``, so the next waits longer."""
        turn = self._turns.get(session)
        if turn is not None:
            turn.said += 1
            turn.quiet_since = now

    def turn(self, session: str) -> object | None:
        """Return the turn ``session`` is in, as a token, or None.

        A phrase picked for a turn is said only while the same turn goes on, not after a stop
        and a new turn of the same session.
        """
        return self._turns.get(session)

    @property
    def sessions(self) -> list[str]:
        """The sessions with a turn in progress."""
        return list(self._turns)
