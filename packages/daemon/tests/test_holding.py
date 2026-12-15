"""Holding phrases: what they say, that they vary, and when the daemon says them."""

from __future__ import annotations

import io
import json
import random
import threading
import time
from collections.abc import Callable
from itertools import pairwise
from typing import cast

import pytest
from daemon_helpers import FakeEngine, Running, eventually, said

from fish_audio_suite_daemon import DaemonConfig, DaemonError
from fish_audio_suite_daemon import cli as cli_module
from fish_audio_suite_daemon.holding import (
    Activity,
    HoldingTimer,
    PhrasePicker,
    describe,
    tool_input_summary,
)
from fish_audio_suite_daemon.service import DaemonService
from fish_audio_suite_voice import SpeakResult

# -- describe ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "tool_input", "expected"),
    [
        ("Read", {"file_path": "/repo/src/engine.py"}, Activity("read", "engine.py")),
        ("Edit", {"file_path": "C:\\repo\\notes.md"}, Activity("edit", "notes.md")),
        ("Write", {}, Activity("edit", None)),
        ("Bash", {"command": "uv run pytest packages/daemon -q"}, Activity("test")),
        ("Bash", {"command": "git status"}, Activity("git")),
        ("Bash", {"command": "uv run ruff check ."}, Activity("lint")),
        ("Bash", {"command": "npm install left-pad"}, Activity("install")),
        ("Bash", {"command": "ls -la"}, Activity("run")),
        ("Bash", {"command": "git commit -m 'make it faster'"}, Activity("git")),
        ("Bash", {"command": "cd packages && python -m pytest -q"}, Activity("test")),
        ("Bash", {"command": "echo pytest"}, Activity("run")),
        ("Bash", {"command": "make wheel"}, Activity("build")),
        ("Grep", {"pattern": "barge_in"}, Activity("search", "barge_in")),
        ("Grep", {"pattern": r"def \w+\("}, Activity("search", None)),
        ("WebFetch", {"url": "https://www.fish.audio/docs/x"}, Activity("web", "fish.audio")),
        ("Agent", {"description": "audit the tests"}, Activity("agent", "audit the tests")),
        ("TodoWrite", {}, Activity("plan")),
        ("mcp__github__get_issue", {}, Activity("work")),
    ],
)
def test_describe_names_the_work_and_its_target(
    tool: str, tool_input: dict[str, object], expected: Activity
) -> None:
    assert describe(tool, tool_input) == expected


def test_the_voice_plugins_own_tools_get_no_phrase() -> None:
    assert describe("mcp__plugin_fish-voice_fish-voice__speak", {}) is None


def test_the_hook_sends_only_short_known_fields() -> None:
    summary = tool_input_summary(
        {"file_path": "a.py", "content": "x" * 10_000, "command": "y" * 1000, "n": 3}
    )
    assert set(summary) == {"file_path", "command"}
    assert len(summary["command"]) == 300
    assert tool_input_summary("not a dict") == {}
    long_path = "/deep" * 100 + "/engine.py"
    assert tool_input_summary({"file_path": long_path})["file_path"].endswith("/engine.py")


# -- the picker ----------------------------------------------------------------------------


def _rng(seed: int) -> random.Random:
    return random.Random(seed)  # noqa: S311 - seeded for repeatable choices, not secrets


def test_a_phrase_names_the_target() -> None:
    phrase = PhrasePicker(_rng(1)).pick(Activity("read", "engine.py"), 0)
    assert "engine.py" in phrase


def test_the_same_wording_never_comes_twice_in_a_row() -> None:
    picker = PhrasePicker(_rng(7))
    phrases = [picker.pick(Activity("test"), 0) for _ in range(50)]
    assert all(a != b for a, b in pairwise(phrases))
    assert len(set(phrases)) > 1


def test_a_long_wait_says_it_is_still_at_it() -> None:
    picker = PhrasePicker(_rng(3))
    phrase = picker.pick(Activity("test"), 1)
    assert "still" in phrase.lower()
    assert "running the tests" in phrase


def test_an_unknown_kind_falls_back_to_a_plain_phrase() -> None:
    assert PhrasePicker(_rng(0)).pick(Activity("teleport", "mars"), 0)


# -- the timer -----------------------------------------------------------------------------


def test_the_first_phrase_waits_for_silence_and_later_ones_wait_longer() -> None:
    timer = HoldingTimer(first_s=4, next_s=12, max_gap_s=60)
    timer.tool("s", Activity("read", "a.py"), now=0)
    assert timer.due(3.9) is None
    assert timer.due(4.0) == ("s", Activity("read", "a.py"), 0)
    timer.said("s", 4.0)
    assert timer.due(15.0) is None
    assert timer.due(16.0) == ("s", Activity("read", "a.py"), 1)
    assert [timer.gap(n) for n in range(5)] == [4, 12, 24, 48, 60]


def test_speech_ends_the_silence_and_a_new_tool_starts_its_own() -> None:
    timer = HoldingTimer(first_s=4)
    timer.tool("s", Activity("read"), now=0)
    timer.heard(3)
    assert timer.due(6.9) is None
    timer.tool("s", Activity("test"), now=5)  # the wait is for this tool now
    assert timer.due(8.9) is None
    assert timer.due(9) == ("s", Activity("test"), 0)


def test_no_phrase_while_no_tool_runs() -> None:
    timer = HoldingTimer(first_s=4)
    timer.tool("s", Activity("git"), now=0, tool_id="t1")
    timer.tool_done("s", now=0.2, tool_id="t1")  # git log was quick; Claude writes its reply
    assert timer.due(30) is None
    timer.tool("s", Activity("run"), now=31, tool_id="t2")
    assert timer.due(35) == ("s", Activity("run"), 0)


def test_an_end_heard_before_its_start_leaves_nothing_running() -> None:
    timer = HoldingTimer(first_s=4)
    timer.tool("s", Activity("read"), now=0, tool_id="a")
    timer.tool_done("s", now=1, tool_id="b")  # b's end came first
    timer.tool("s", Activity("read"), now=1, tool_id="b")
    timer.tool_done("s", now=1, tool_id="a")
    assert timer.due(100) is None


def test_the_gaps_come_from_the_environment() -> None:
    timer = HoldingTimer.from_env(
        {"FISH_VOICE_HOLDING_FIRST_S": "6", "FISH_VOICE_HOLDING_NEXT_S": "120"}
    )
    assert (timer.gap(0), timer.gap(1), timer.gap(2)) == (6.0, 120.0, 120.0)
    default = HoldingTimer.from_env({"FISH_VOICE_HOLDING_NEXT_S": "soon"})
    assert (default.gap(0), default.gap(1), default.gap(2)) == (4.0, 30.0, 60.0)


def test_claudes_reply_stops_a_holding_phrase(engine: FakeEngine) -> None:
    engine.hold_speech = threading.Event()
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        service.working("s1", tool="Bash")
        eventually(lambda: engine.speak_calls)
        handles = len(engine.handle_stops)
        service.speak_stream(session="s1", stream="t:1", text="Done. ", end=True)
        eventually(lambda: len(engine.handle_stops) > handles)
    finally:
        engine.hold_speech.set()
        service.close()


def test_a_finished_tool_says_nothing(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        service.working("s1", tool="Bash", tool_id="t1")
        service.working("s1", tool="Bash", tool_id="t1", finished=True)
        time.sleep(0.2)
        assert engine.speak_calls == []
    finally:
        service.close()


def test_a_finished_turn_says_nothing_more() -> None:
    timer = HoldingTimer(first_s=1)
    timer.tool("s", Activity("read"), now=0)
    timer.done("s")
    assert timer.due(100) is None


# -- the daemon ----------------------------------------------------------------------------


def _service(engine: FakeEngine) -> DaemonService:
    return DaemonService(
        engine, DaemonConfig(), holding=HoldingTimer(first_s=0.05, next_s=10), holding_tick_s=0.01
    )


def test_the_daemon_says_a_phrase_for_a_session_with_a_mod(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        assert service.working("s1", tool="Read", tool_input={"file_path": "x/engine.py"}) == {
            "holding": True
        }
        eventually(lambda: engine.speak_calls)
        assert "engine dot pie" in engine.speak_calls[0]  # said as a path is read aloud
        assert len(engine.speak_calls) == 1  # the next one waits much longer
    finally:
        service.close()


def test_without_a_speaking_mod_nothing_is_said(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        assert service.working("s1", tool="Read") == {"holding": False}
        service.set_mod("s2", attached=True, speak_mode="off")
        assert service.working("s2", tool="Read") == {"holding": False}
    finally:
        service.close()


def test_the_end_of_the_turn_or_a_stop_ends_the_phrases(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        service.working("s1", tool="Bash", tool_input={"command": "pytest"})
        assert service.working("s1", done=True) == {"holding": False}
        service.working("s1", tool="Bash", tool_input={"command": "pytest"})
        service.stop(session="s1")
        assert service.working("s1", tool="mcp__x_fish-voice__speak") == {"holding": False}
    finally:
        service.close()


def test_a_holding_phrase_does_not_count_as_the_session_speaking(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True, speak_mode="final")
        service.working("s1", tool="Read")
        eventually(lambda: engine.speak_calls)
        service.speak("The answer.", session="s1", final=True)
        assert engine.speak_calls[-1] == "The answer."
    finally:
        service.close()


def test_the_working_route_and_the_hook_command(
    make_daemon: Callable[..., Running], monkeypatch: pytest.MonkeyPatch
) -> None:
    running = make_daemon()
    running.client.set_mod("s1", attached=True)
    assert running.client.working("s1", tool="Read") == {"holding": True}
    assert running.client.working("s1", done=True) == {"holding": False}

    class Stdin:
        def __init__(self, data: str) -> None:
            self.buffer = io.BytesIO(data.encode())

    hook = {
        "session_id": "s1",
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "pytest"},
    }
    monkeypatch.setattr("sys.stdin", cast("io.TextIOWrapper", Stdin(json.dumps(hook))))
    assert cli_module.main(["--state-dir", str(running.directory), "working"]) == 0
    assert running.daemon.service.working("s1") == {"holding": True}  # a query starts nothing
    monkeypatch.setattr("sys.stdin", cast("io.TextIOWrapper", Stdin("not json")))
    assert cli_module.main(["--state-dir", str(running.directory), "working"]) == 0


def test_a_phrase_does_not_take_the_floor(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.claim_floor("talking")
        service.set_mod("s1", attached=True)
        service.working("s1", tool="Read")
        eventually(lambda: engine.speak_calls)
        assert service.status()["floor"] == "talking"
    finally:
        service.close()


def test_a_blank_tool_name_starts_nothing(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        assert service.working("s1", tool="  ") == {"holding": False}
    finally:
        service.close()


def test_a_late_tool_from_an_ended_turn_starts_nothing() -> None:
    timer = HoldingTimer(first_s=1)
    timer.done("s", at=100.0)
    assert not timer.tool("s", Activity("read"), now=0, at=99.0)  # its hook started first
    assert timer.sessions == []
    assert timer.tool("s", Activity("read"), now=0, at=101.0)


def test_a_late_end_from_an_earlier_turn_ends_nothing() -> None:
    timer = HoldingTimer(first_s=1)
    timer.tool("s", Activity("read"), now=0, at=200.0)
    timer.done("s", at=150.0)
    assert timer.sessions == ["s"]


def test_a_turn_with_no_tool_for_long_is_dropped_and_gaps_never_overflow() -> None:
    timer = HoldingTimer(first_s=1, idle_s=600)
    timer.tool("s", Activity("read"), now=0)
    assert timer.due(700) is None
    assert timer.sessions == []
    assert timer.gap(5000) == timer.max_gap_s


def test_words_said_over_a_phrase_are_heard(engine: FakeEngine) -> None:
    engine.spoken.put(SpeakResult(completed=False, heard="One", interrupted_by="barge_in"))
    engine.heard.put(said("wait, use the other file"))
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        service.working("s1", tool="Read")
        events = eventually(
            lambda: [e for e in service.hub.poll(0, 0)[0] if e["type"] == "utterance"]
        )
        assert events[0]["text"] == "wait, use the other file"
        assert events[0]["barge_in"] is True
    finally:
        service.close()


def test_the_end_of_the_turn_stops_a_phrase_being_said(engine: FakeEngine) -> None:
    engine.hold_speech = threading.Event()  # the phrase goes on until stopped
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        service.working("s1", tool="Read")
        eventually(lambda: engine.speak_calls)
        handles = len(engine.handle_stops)
        assert service.working("s1", done=True) == {"holding": False}
        eventually(lambda: len(engine.handle_stops) > handles)
    finally:
        engine.hold_speech.set()
        service.close()


def test_a_phrase_picked_for_an_ended_turn_is_not_said_in_the_next(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        service.working("s1", tool="Read")
        with service._cond:  # pyright: ignore[reportPrivateUsage]
            old = service._holding.turn("s1")  # pyright: ignore[reportPrivateUsage]
        service.working("s1", done=True)
        service.working("s1", tool="Edit")  # a new turn of the same session
        service._say_holding("s1", "Reading the file.", old)  # pyright: ignore[reportPrivateUsage]
        assert "Reading the file." not in engine.speak_calls
    finally:
        service.close()


def test_a_closed_daemon_says_no_phrase(engine: FakeEngine) -> None:
    service = _service(engine)
    service.set_mod("s1", attached=True)
    service.working("s1", tool="Read")
    with service._cond:  # pyright: ignore[reportPrivateUsage]
        turn = service._holding.turn("s1")  # pyright: ignore[reportPrivateUsage]
    service.close()
    service._say_holding("s1", "Reading the file.", turn)  # pyright: ignore[reportPrivateUsage]
    assert "Reading the file." not in engine.speak_calls


def test_a_turn_says_at_most_three_phrases() -> None:
    timer = HoldingTimer(first_s=1, next_s=1, max_gap_s=1)
    timer.tool("s", Activity("read"), now=0)
    for n in range(3):
        assert timer.due(100.0 * (n + 1)) is not None
        timer.said("s", 100.0 * (n + 1))
    assert timer.due(301) is None  # the turn and its tool go on: only the cap holds it


def test_a_hook_id_with_no_mod_is_the_one_speaking_mod(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.set_mod("process-id", attached=True)  # a resumed session's mod
        assert service.working("transcript-id", tool="Read") == {"holding": True}
        eventually(lambda: engine.speak_calls)
        assert service.working("transcript-id", done=True) == {"holding": False}
        service.set_mod("other", attached=True)  # two mods: which one is meant is unknown
        assert service.working("transcript-id", tool="Read") == {"holding": False}
    finally:
        service.close()


def test_a_hook_naming_a_mods_later_id_is_that_mod(engine: FakeEngine) -> None:
    service = _service(engine)
    try:
        service.set_mod("first", attached=True)
        service.set_mod("other", attached=True)  # a second mod: no guessing
        service.set_mod("first", attached=True, aliases=["resumed"])  # after a /resume
        assert service.working("resumed", tool="Read") == {"holding": True}
        eventually(lambda: engine.speak_calls)
        service.stop(session="resumed")  # Esc in the resumed conversation
        assert service.working("first") == {"holding": False}
        service.set_mod("other", attached=False)
        service.set_mod("first", attached=False)  # its aliases go with it
        assert service.working("resumed", tool="Read") == {"holding": False}
    finally:
        service.close()


def test_the_mod_route_takes_aliases(make_daemon: Callable[..., Running]) -> None:
    running = make_daemon()
    running.client.set_mod("first", attached=True, aliases=["resumed"])
    assert running.client.working("resumed", tool="Read") == {"holding": True}
    with pytest.raises(DaemonError):
        running.client._post("/v1/mod", {"session": "s", "attached": True, "aliases": "x"})  # pyright: ignore[reportPrivateUsage]


def test_the_environment_can_turn_the_phrases_off() -> None:
    timer = HoldingTimer.from_env({"FISH_VOICE_HOLDING_PHRASES": "off"})
    assert not timer.tool("s", Activity("read"), now=0)
    assert timer.due(100) is None
    assert HoldingTimer.from_env({"FISH_VOICE_HOLDING_PHRASES": "on"}).enabled
    assert HoldingTimer.from_env({}).enabled


def test_a_stop_for_every_session_turns_away_tools_from_before_it() -> None:
    timer = HoldingTimer(first_s=1)
    timer.done(None, at=100.0)
    assert not timer.tool("s", Activity("read"), now=0, at=99.0)
    assert timer.tool("s", Activity("read"), now=0, at=101.0)


def test_the_last_tool_ending_stops_its_phrase(engine: FakeEngine) -> None:
    engine.hold_speech = threading.Event()
    service = _service(engine)
    try:
        service.set_mod("s1", attached=True)
        service.working("s1", tool="Bash", tool_id="t1")
        eventually(lambda: engine.speak_calls)
        handles = len(engine.handle_stops)
        service.working("s1", tool="Bash", tool_id="t1", finished=True)
        eventually(lambda: len(engine.handle_stops) > handles)
    finally:
        engine.hold_speech.set()
        service.close()
