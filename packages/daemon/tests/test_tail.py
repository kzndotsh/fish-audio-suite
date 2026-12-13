"""``tail``: the utterances addressed to a session, one ``heard:`` line each."""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from daemon_helpers import Running, eventually

from fish_audio_suite_daemon import tail
from fish_audio_suite_daemon.cli import main


def _poke(running: Running) -> None:
    running.daemon.service.hub.publish("state", state="idle")


def _nothing() -> None:
    return None


class _Tail:
    """``follow`` running on a thread, writing into a buffer."""

    def __init__(self, directory: Path, **kwargs: object) -> None:
        self.wake = _nothing
        self.out = io.StringIO()
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=lambda: tail.follow(
                directory,
                out=self.out,
                stop=self.stop,
                retry_first_s=0.01,
                retry_max_s=0.02,
                **kwargs,  # pyright: ignore[reportArgumentType]
            ),
            daemon=True,
        )
        self.thread.start()

    def lines(self) -> list[str]:
        return self.out.getvalue().splitlines()

    def finish(self) -> None:
        self.stop.set()
        self.wake()  # the stop is looked at as each event arrives
        self.thread.join(timeout=5)
        assert not self.thread.is_alive()


@contextmanager
def _following(running: Running, **kwargs: object) -> Generator[_Tail]:
    follower = _Tail(running.directory, **kwargs)
    follower.wake = lambda: _poke(running)
    eventually(lambda: running.daemon.service.hub.clients == 1)  # it has subscribed
    try:
        yield follower
    finally:
        follower.finish()


def _say(running: Running, text: str, session: str | None, **extra: object) -> None:
    running.daemon.service.hub.publish(
        "utterance", text=text, duration_s=1.0, session=session, **extra
    )


def test_a_line_is_heard_and_the_text_on_one_line() -> None:
    assert tail.line_for("run the tests") == "heard: run the tests"
    assert tail.line_for("  two\nlines \t here ") == "heard: two lines here"


def test_every_utterance_is_printed_as_a_heard_line(running: Running) -> None:
    with _following(running) as follower:
        _say(running, "run the tests", "a")
        _say(running, "and lint", None)
        eventually(lambda: len(follower.lines()) == 2)
        assert follower.lines() == ["heard: run the tests", "heard: and lint"]


def test_only_the_named_sessions_utterances_are_printed(running: Running) -> None:
    with _following(running, session="a") as follower:
        _say(running, "for b", "b")
        _say(running, "for nobody", None)
        _say(running, "for a", "a")
        eventually(follower.lines)
        assert follower.lines() == ["heard: for a"]


def test_a_session_tail_takes_a_free_floor_so_background_words_reach_it(running: Running) -> None:
    assert running.client.status()["floor"] is None  # no voice call has claimed it yet
    with _following(running, session="a"):
        eventually(lambda: running.client.status()["floor"] == "a")


def test_a_session_tail_leaves_a_floor_another_session_holds(running: Running) -> None:
    running.client.claim_floor("b")
    with _following(running, session="a") as follower:
        _say(running, "sync", "a")  # printed after the connect's floor check
        eventually(lambda: follower.lines() == ["heard: sync"])
        assert running.client.status()["floor"] == "b"


def test_other_events_and_empty_utterances_print_nothing(running: Running) -> None:
    with _following(running) as follower:
        running.daemon.service.hub.publish("state", state="speaking")
        _say(running, "", "a")
        _say(running, "after", "a")
        eventually(follower.lines)
        assert follower.lines() == ["heard: after"]


def test_a_barge_in_utterance_is_printed_too(running: Running) -> None:
    with _following(running) as follower:
        _say(running, "wait", "a", barge_in=True)
        eventually(lambda: follower.lines() == ["heard: wait"])


def test_nothing_is_printed_for_a_session_with_a_mod_attached(running: Running) -> None:
    running.client.set_mod("a", attached=True)
    with _following(running, unless_mod=True) as follower:
        _say(running, "the mod sends this", "a")
        _say(running, "nobody has a mod here", "b")
        _say(running, "and no session at all", None)
        eventually(lambda: len(follower.lines()) == 2)
        assert follower.lines() == ["heard: nobody has a mod here", "heard: and no session at all"]
    running.client.set_mod("a", attached=False)


def test_a_mod_that_goes_away_hands_the_words_back(running: Running) -> None:
    running.client.set_mod("a", attached=True)
    with _following(running, unless_mod=True) as follower:
        _say(running, "first", "a")  # the mod has it
        _say(running, "sync", "b")  # printed, so the first has been looked at by now
        eventually(lambda: follower.lines() == ["heard: sync"])
        running.client.set_mod("a", attached=False)
        _say(running, "second", "a")
        eventually(lambda: len(follower.lines()) == 2)
        assert follower.lines() == ["heard: sync", "heard: second"]


def test_it_waits_quietly_for_a_daemon_and_reconnects(
    make_daemon: Callable[..., Running], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "state"
    follower = _Tail(directory)  # no daemon yet
    time.sleep(0.05)
    running = make_daemon()
    follower.wake = lambda: _poke(running)
    assert running.directory == directory
    eventually(lambda: running.daemon.service.hub.clients == 1)
    _say(running, "hello at last", "a")
    eventually(lambda: follower.lines() == ["heard: hello at last"])
    follower.finish()
    assert capsys.readouterr() == ("", "")  # no chatter on stdout or stderr


def test_it_reconnects_when_the_daemon_drops_the_stream(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    connects: list[None] = []
    real = tail.DaemonClient.events

    def counted(self: tail.DaemonClient, **kwargs: Any) -> Generator[Any]:
        connects.append(None)
        return real(self, **kwargs)

    monkeypatch.setattr(tail.DaemonClient, "events", counted)
    with _following(running) as follower:
        _say(running, "one", "a")
        eventually(lambda: follower.lines() == ["heard: one"])
        assert len(connects) == 1
        running.daemon.service.hub.close()  # ends every stream, as a restart would
        eventually(lambda: len(connects) >= 2)  # it tried again (the closed hub refuses it)
        assert follower.thread.is_alive()


def test_it_ends_when_its_output_is_closed(running: Running) -> None:
    class Closed(io.StringIO):
        def write(self, _text: str) -> int:
            raise BrokenPipeError

    out = Closed()
    thread = threading.Thread(
        target=lambda: tail.follow(running.directory, out=out, retry_first_s=0.01), daemon=True
    )
    thread.start()
    eventually(lambda: running.daemon.service.hub.clients == 1)
    _say(running, "anyone there", "a")
    thread.join(timeout=5)
    assert not thread.is_alive()


@pytest.mark.skipif(sys.platform == "win32", reason="a closed pipe is EINVAL on Windows")
def test_a_closed_stdout_is_pointed_at_the_null_device_so_the_exit_is_quiet(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)  # the monitor went away
    stdout = os.fdopen(write_end, "w")
    monkeypatch.setattr(sys, "stdout", stdout)
    thread = threading.Thread(
        target=lambda: tail.follow(running.directory, retry_first_s=0.01), daemon=True
    )
    thread.start()
    eventually(lambda: running.daemon.service.hub.clients == 1)
    _say(running, "anyone there", "a")
    thread.join(timeout=5)
    assert not thread.is_alive()
    stdout.write("the exit's flush")
    stdout.flush()  # no BrokenPipeError: the descriptor is the null device now
    stdout.close()


def test_the_command_tails_until_interrupted(
    running: Running, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[str | None, bool]] = []

    def interrupted(_directory: Path, *, session: str | None, unless_mod: bool) -> None:
        seen.append((session, unless_mod))
        raise KeyboardInterrupt

    monkeypatch.setattr("fish_audio_suite_daemon.cli.follow", interrupted)
    assert (
        main(["--state-dir", str(running.directory), "tail", "--session", "a", "--unless-mod"]) == 0
    )
    assert seen == [("a", True)]
    assert capsys.readouterr() == ("", "")
