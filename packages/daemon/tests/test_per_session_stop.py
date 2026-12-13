"""Stop, mute and hush end only what they should: one session's calls, or only the listening."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from daemon_helpers import Running, eventually, said

from fish_audio_suite_daemon import DaemonError
from fish_audio_suite_voice import CallHandle, SpeakResult


def _in_thread(results: list[Any], call: Any, *args: Any, **kwargs: Any) -> threading.Thread:
    thread = threading.Thread(
        target=lambda: results.append(call(*args, **kwargs)), daemon=True, name="test-client"
    )
    thread.start()
    return thread


def _two_speeches(
    running: Running,
) -> tuple[list[Any], list[Any], threading.Thread, threading.Thread]:
    """Session a speaks (held), and session b waits behind it for the engine."""
    running.engine.hold_speech = threading.Event()
    first: list[Any] = []
    second: list[Any] = []
    one = _in_thread(first, running.client.speak, "from a", session="a")
    eventually(lambda: running.engine.state == "speaking")
    two = _in_thread(second, running.client.speak, "from b", session="b")
    eventually(lambda: len(running.daemon.service._calls) == 2)  # pyright: ignore[reportPrivateUsage]
    return first, second, one, two


def test_stop_for_a_session_leaves_another_sessions_queued_speech(running: Running) -> None:
    first, second, one, two = _two_speeches(running)
    assert running.client.stop(session="a") == {"stopped": True}
    one.join(timeout=3)
    assert first[0]["interrupted_by"] == "stop"
    eventually(lambda: running.engine.state == "speaking")  # b took the engine
    assert second == []
    assert running.engine.stops == 0  # no stop-all reached the engine
    assert running.engine.hold_speech is not None
    running.engine.hold_speech.set()
    two.join(timeout=3)
    assert second[0]["completed"] is True
    assert running.engine.speak_calls == ["from a", "from b"]


def test_stop_without_a_session_ends_every_session(running: Running) -> None:
    first, second, one, two = _two_speeches(running)
    running.client.stop()
    one.join(timeout=3)
    two.join(timeout=3)
    assert first[0]["interrupted_by"] == "stop"
    assert second[0]["interrupted_by"] == "stop"
    assert running.engine.stops >= 1


def test_a_stop_for_a_session_ends_a_call_that_named_no_session_under_the_floor(
    running: Running,
) -> None:
    running.client.claim_floor("a")
    running.engine.hold_speech = threading.Event()
    results: list[Any] = []
    thread = _in_thread(results, running.client.speak, "no session named")
    eventually(lambda: running.engine.state == "speaking")
    running.client.stop(session="a")  # it is a's: the floor holder was addressed
    thread.join(timeout=3)
    assert results[0]["interrupted_by"] == "stop"


def test_stop_for_a_session_cancels_only_its_streams(running: Running) -> None:
    running.engine.hold_speech = threading.Event()
    client = running.client
    client.speak_stream(session="a", stream="t", text="Hello from a. ")
    eventually(lambda: running.engine.state == "speaking")
    client.speak_stream(session="b", stream="t", text="Hello from b. ", end=True)
    client.stop(session="a")
    assert client.speak_stream(session="a", stream="t", text="more")["active"] is False
    running.engine.hold_speech.set()
    eventually(lambda: "Hello from b. " in running.engine.speak_calls)


def test_stop_for_a_session_ends_the_toggle_listen_only_when_it_holds_the_floor(
    running: Running,
) -> None:
    running.client.claim_floor("a")
    running.client.arm()
    eventually(lambda: running.engine.state == "listening")
    running.client.stop(session="b")
    assert running.client.status()["armed"] is True
    running.client.stop(session="a")
    eventually(lambda: running.client.status()["armed"] is False)


def test_stop_for_a_session_forgets_only_its_spoke_note(running: Running) -> None:
    running.client.speak("hi", session="a")
    running.client.speak("hi", session="b")
    running.client.stop(session="a")
    assert running.client.speak("done", session="a", final=True).get("skipped") is None
    assert running.client.speak("done", session="b", final=True)["skipped"] is True


@pytest.mark.parametrize("session", ["", "x" * 201])
def test_a_blank_or_long_session_is_a_400(running: Running, session: str) -> None:
    with pytest.raises(DaemonError) as caught:
        running.client.stop(session=session)
    assert caught.value.status == 400


def test_mute_ends_a_listen_but_not_a_speech_another_session_has_queued(
    running: Running,
) -> None:
    running.engine.hold_speech = threading.Event()
    speech: list[Any] = []
    heard: list[Any] = []
    talking = _in_thread(speech, running.client.speak, "from a", session="a")
    eventually(lambda: running.engine.state == "speaking")
    listening = _in_thread(heard, running.client.listen, session="b")
    eventually(lambda: len(running.daemon.service._calls) == 2)  # pyright: ignore[reportPrivateUsage]
    running.client.mute(True)
    listening.join(timeout=3)
    assert heard[0] == {"text": None}  # ended by the mute, after it was called
    assert running.engine.stops == 0
    assert running.engine.state == "speaking"  # the speech carried on
    running.engine.hold_speech.set()
    talking.join(timeout=3)
    assert speech[0]["completed"] is True


def test_mute_ends_a_listen_in_progress_and_leaves_the_queued_speech(running: Running) -> None:
    heard: list[Any] = []
    listening = _in_thread(heard, running.client.listen, session="b")
    eventually(lambda: running.engine.state == "listening")
    speech: list[Any] = []
    talking = _in_thread(speech, running.client.speak, "from a", session="a")
    eventually(lambda: len(running.daemon.service._calls) == 2)  # pyright: ignore[reportPrivateUsage]
    running.client.mute(True)
    listening.join(timeout=3)
    talking.join(timeout=3)
    assert heard[0]["text"] is None
    assert speech[0]["completed"] is True  # not cancelled by the mute
    assert running.engine.stops == 0


def test_a_converse_muted_while_it_speaks_finishes_the_speech_and_skips_the_listen(
    running: Running,
) -> None:
    running.engine.hold_speech = threading.Event()
    results: list[Any] = []
    thread = _in_thread(results, running.client.converse, "question?", session="a")
    eventually(lambda: running.engine.state == "speaking")
    running.client.mute(True)
    running.engine.hold_speech.set()
    thread.join(timeout=3)
    assert results[0]["speak"]["completed"] is True
    assert results[0]["listen"] == {"text": None, "muted": True}


def test_a_foreground_call_takes_the_mic_without_ending_other_sessions_calls(
    running: Running,
) -> None:
    # The armed loop's listen is ended for a call; nothing else is.
    running.client.arm()
    eventually(lambda: running.engine.state == "listening")
    first, second, one, two = _two_speeches(running)  # a's speech took the mic from the loop
    assert running.engine.hold_speech is not None
    running.engine.hold_speech.set()
    one.join(timeout=3)
    two.join(timeout=3)
    assert first[0]["completed"]
    assert second[0]["completed"]  # b's queued call was not ended with the loop's listen
    assert running.engine.stops == 0


def test_a_stream_listens_for_the_words_that_cut_it_off_on_its_own_handle(
    running: Running,
) -> None:
    running.engine.spoken.put(SpeakResult(False, "Hel", "barge_in"))
    running.engine.heard.put(said("wait"))
    running.client.speak_stream(session="a", stream="t", text="Hello there. ", end=True)
    eventually(lambda: any(kind == "listen" for kind, _ in running.engine.handles_seen))
    speak = next(h for kind, h in running.engine.handles_seen if kind == "speak")
    listen = next(h for kind, h in running.engine.handles_seen if kind == "listen")
    assert isinstance(speak, CallHandle)
    assert listen is speak  # the engine keeps its slot for the same handle
    assert running.engine.then_listen_calls == [True]


def test_converse_keeps_the_engine_for_its_own_listen(running: Running) -> None:
    running.client.converse("question?", session="a", timeout_s=0.05)
    handles = [h for _, h in running.engine.handles_seen]
    assert handles[0] is handles[1]
    assert running.engine.then_listen_calls == [True]
    running.client.converse("no listen", session="a", listen=False)
    assert running.engine.then_listen_calls == [True, False]


def test_the_engine_is_released_after_a_converse_that_never_listened(running: Running) -> None:
    running.client.mute(True)
    running.client.converse("question?", session="a")
    assert running.engine.handle_stops  # the handle is stopped on the way out
