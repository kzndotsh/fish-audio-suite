"""Mute, the floor, toggle arming and the always-on loop."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest
from daemon_helpers import Running, eventually, said

from fish_audio_suite_daemon import DaemonConfig, DaemonError
from fish_audio_suite_voice import RecognitionError


def _wait_for(stream: Any, kind: str) -> dict[str, Any]:
    return next(e for e in stream if e["type"] == kind)


# -- mute --------------------------------------------------------------------------------


def test_status_describes_the_daemon(running: Running) -> None:
    status = running.client.status()
    assert status["state"] == "idle"
    assert status["listen_mode"] == "toggle"
    assert status["armed"] is False
    assert status["muted"] is False
    assert status["voice_id"] == "voice-1"
    assert status["floor"] is None
    assert status["protocol"] == 1
    assert isinstance(status["pid"], int)
    assert status["version"]


def test_muted_listen_returns_null_at_once_without_touching_the_engine(running: Running) -> None:
    assert running.client.mute(True) == {"muted": True}
    assert running.client.status()["state"] == "muted"
    assert running.client.listen() == {"text": None, "muted": True}
    assert running.client.converse("hi")["listen"] == {"text": None, "muted": True}
    assert running.engine.listen_calls == []
    running.client.mute(False)
    assert running.client.status()["state"] == "idle"


def test_muting_does_not_silence_speech(running: Running) -> None:
    running.client.mute(True)
    assert running.client.speak("still talking")["completed"] is True


def test_muting_ends_a_listen_in_progress(running: Running) -> None:
    results: list[Any] = []
    thread = threading.Thread(target=lambda: results.append(running.client.listen()))
    thread.start()
    eventually(lambda: running.engine.state == "listening")
    running.client.mute(True)
    thread.join(timeout=3)
    assert results == [{"text": None}]


def test_mute_is_an_event_only_when_it_changes(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.client.mute(False)
    running.client.mute(True)
    assert _wait_for(stream, "muted")["muted"] is True
    running.client.mute(False)
    assert _wait_for(stream, "muted")["muted"] is False
    stream.close()


# -- the floor ---------------------------------------------------------------------------


def test_the_last_session_to_claim_holds_the_floor(running: Running) -> None:
    assert running.client.claim_floor("repo-a") == {"floor": "repo-a"}
    assert running.client.claim_floor("repo-b") == {"floor": "repo-b"}
    assert running.client.status()["floor"] == "repo-b"


def test_speak_listen_and_converse_take_the_floor(running: Running) -> None:
    running.client.speak("hi", session="speaker")
    assert running.client.status()["floor"] == "speaker"
    running.client.listen(session="listener", timeout_s=0.01)
    assert running.client.status()["floor"] == "listener"
    running.client.converse("hi", session="talker", listen=False)
    assert running.client.status()["floor"] == "talker"


def test_a_call_without_a_session_leaves_the_floor_alone(running: Running) -> None:
    running.client.claim_floor("repo-a")
    running.client.speak("hi")
    running.client.listen(timeout_s=0.01)
    assert running.client.status()["floor"] == "repo-a"


def test_a_session_name_is_trimmed_and_a_change_is_an_event(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.client.claim_floor("  repo-a ")
    running.client.claim_floor("repo-a")
    running.client.claim_floor("repo-b")
    first = _wait_for(stream, "floor")
    second = _wait_for(stream, "floor")
    stream.close()
    assert (first["session"], second["session"]) == ("repo-a", "repo-b")


# -- toggle mode -------------------------------------------------------------------------


def test_arm_in_toggle_mode_listens_once_and_publishes_the_utterance(running: Running) -> None:
    running.client.claim_floor("repo-a")
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    assert running.client.arm() == {"armed": True, "listen_mode": "toggle"}
    assert running.client.status()["armed"] is True
    running.engine.heard.put(said("add a test", 2.0))
    heard = _wait_for(stream, "utterance")
    assert heard["text"] == "add a test"
    assert heard["session"] == "repo-a"
    assert heard["duration_s"] == 2.0
    off = _wait_for(stream, "armed")
    while off["armed"]:
        off = _wait_for(stream, "armed")
    stream.close()
    assert running.client.status()["armed"] is False
    # One listen: it ended with the utterance and listened for nothing more.
    assert running.engine.state == "idle"
    assert len(running.engine.listen_calls) == 1


def test_a_second_arm_in_toggle_mode_stops_the_listen(running: Running) -> None:
    running.client.arm()
    eventually(lambda: running.engine.state == "listening")
    assert running.client.arm() == {"armed": False, "listen_mode": "toggle", "toggled_off": True}
    assert running.client.status()["armed"] is False
    eventually(lambda: running.engine.state == "idle")
    running.engine.heard.put(said("too late"))
    # Nothing is listening now, so the queued words stay unheard.
    assert running.engine.heard.qsize() == 1


def test_toggle_arming_ends_by_itself_after_its_timeout(running: Running) -> None:
    running.client.arm(timeout_s=0.05)
    eventually(lambda: running.client.status()["armed"] is False)


def test_disarm_and_stop_end_a_toggle_listen(running: Running) -> None:
    running.client.arm()
    eventually(lambda: running.engine.state == "listening")
    assert running.client.disarm() == {"armed": False}
    assert running.client.status()["armed"] is False
    running.client.arm()
    eventually(lambda: running.engine.state == "listening")
    running.client.stop()
    assert running.client.status()["armed"] is False


def test_muting_ends_a_toggle_listen(running: Running) -> None:
    running.client.arm()
    eventually(lambda: running.engine.state == "listening")
    running.client.mute(True)
    # Disarmed before mute answers: no wait, and an arm right after is refused.
    assert running.client.status()["armed"] is False
    with pytest.raises(DaemonError) as raised:
        running.client.arm()
    assert raised.value.code == "muted"


def test_a_toggle_timeout_runs_out_while_a_foreground_call_holds_the_mic(
    running: Running,
) -> None:
    gate = threading.Event()
    running.engine.hold_speech = gate
    speaking = threading.Thread(target=running.client.speak, args=("long",), daemon=True)
    speaking.start()
    eventually(lambda: running.engine.state == "speaking")
    running.client.arm(timeout_s=0.05)
    eventually(lambda: running.client.status()["armed"] is False)
    gate.set()
    speaking.join(timeout=3)


def test_arming_while_muted_is_refused(running: Running) -> None:
    running.client.mute(True)
    with pytest.raises(DaemonError) as raised:
        running.client.arm()
    assert (raised.value.status, raised.value.code) == (409, "muted")


def test_a_toggle_listen_that_fails_reports_an_error_and_disarms(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.engine.heard.put(RecognitionError("Fish is down"))
    running.client.arm()
    failed = _wait_for(stream, "error")
    stream.close()
    assert (failed["code"], failed["fatal"]) == ("recognition_failed", False)
    eventually(lambda: running.client.status()["armed"] is False)


def test_a_speak_during_a_toggle_listen_takes_the_mic_then_it_resumes(running: Running) -> None:
    running.client.arm()
    eventually(lambda: running.engine.state == "listening")
    assert running.client.speak("interrupting")["completed"] is True
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.engine.heard.put(said("after the speech"))
    assert _wait_for(stream, "utterance")["text"] == "after the speech"
    stream.close()


# -- always-on mode ----------------------------------------------------------------------


@pytest.fixture
def always_on(make_daemon: Callable[..., Running]) -> Running:
    return make_daemon(DaemonConfig(listen_mode="always-on"))


def test_always_on_arm_publishes_every_utterance_until_disarm(always_on: Running) -> None:
    always_on.client.claim_floor("repo-a")
    stream = always_on.client.events(idle_timeout_s=5)
    next(stream)
    assert always_on.client.arm() == {"armed": True, "listen_mode": "always-on"}
    assert always_on.client.arm() == {"armed": True, "listen_mode": "always-on"}
    always_on.engine.heard.put(said("one"))
    always_on.engine.heard.put(said("two"))
    first = _wait_for(stream, "utterance")
    second = _wait_for(stream, "utterance")
    assert [first["text"], second["text"]] == ["one", "two"]
    assert first["session"] == "repo-a"
    always_on.client.claim_floor("repo-b")
    always_on.engine.heard.put(said("three"))
    assert _wait_for(stream, "utterance")["session"] == "repo-b"
    assert always_on.client.disarm() == {"armed": False}
    stream.close()
    assert always_on.client.status()["armed"] is False


def test_the_always_on_loop_pauses_while_muted(always_on: Running) -> None:
    always_on.client.mute(True)
    always_on.client.arm()
    always_on.engine.heard.put(said("said while muted"))
    calls = len(always_on.engine.listen_calls)
    threading.Event().wait(0.15)
    assert len(always_on.engine.listen_calls) == calls
    assert always_on.engine.heard.qsize() == 1
    stream = always_on.client.events(idle_timeout_s=5)
    next(stream)
    always_on.client.mute(False)
    assert _wait_for(stream, "utterance")["text"] == "said while muted"
    stream.close()


def test_muting_stops_the_loop_listen_in_progress(always_on: Running) -> None:
    always_on.client.arm()
    eventually(lambda: always_on.engine.state == "listening")
    always_on.client.mute(True)
    eventually(lambda: always_on.engine.state == "idle")
    assert always_on.client.status()["state"] == "muted"
    assert always_on.client.status()["armed"] is True


def test_a_foreground_call_pauses_the_loop_and_gets_the_reply(always_on: Running) -> None:
    sub = always_on.daemon.service.hub.subscribe()
    always_on.client.arm()
    eventually(lambda: always_on.engine.state == "listening")
    gate = threading.Event()
    always_on.engine.hold_speech = gate
    replies: list[Any] = []
    thread = threading.Thread(
        target=lambda: replies.append(always_on.client.converse("Question?", timeout_s=2))
    )
    thread.start()
    eventually(lambda: always_on.engine.state == "speaking")
    always_on.engine.heard.put(said("the answer"))
    threading.Event().wait(0.1)  # the loop would have taken it by now if it were listening
    gate.set()
    thread.join(timeout=5)
    assert replies[0]["listen"]["text"] == "the answer"
    types: list[Any] = []
    while (event := sub.get(0)) is not None:
        types.append(event["type"])
    assert "utterance" not in types
    sub.close()


def test_a_foreground_call_takes_the_mic_even_when_a_stop_misses_the_loop_listen(
    always_on: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stop that lands before the engine registered the loop's listen is lost; the call
    # must keep stopping until the listen returns, not wait out the slice.
    monkeypatch.setattr("fish_audio_suite_daemon.service.LISTEN_SLICE_S", 30.0)
    engine = always_on.engine
    always_on.client.arm()
    eventually(lambda: engine.state == "listening")
    real_stop = engine.stop
    missed: list[bool] = []

    def stop_that_misses_once(*, call: Any = None) -> None:
        if not missed:
            missed.append(True)
            return
        real_stop(call=call)

    monkeypatch.setattr(engine, "stop", stop_that_misses_once)
    replies: list[Any] = []
    thread = threading.Thread(
        target=lambda: replies.append(always_on.client.speak("over here")), daemon=True
    )
    thread.start()
    thread.join(timeout=3)
    assert missed
    assert replies
    assert replies[0]["completed"] is True
    disarmed = threading.Thread(target=always_on.client.disarm, daemon=True)
    missed.clear()
    disarmed.start()
    disarmed.join(timeout=3)
    assert not disarmed.is_alive()
    assert always_on.client.status()["armed"] is False


def test_an_always_on_loop_ignores_the_toggle_timeout(always_on: Running) -> None:
    always_on.client.arm(timeout_s=0.01)
    threading.Event().wait(0.1)
    assert always_on.client.status()["armed"] is True


def test_stop_leaves_the_always_on_loop_armed(always_on: Running) -> None:
    always_on.client.arm()
    eventually(lambda: always_on.engine.state == "listening")
    always_on.client.stop()
    assert always_on.client.status()["armed"] is True
    stream = always_on.client.events(idle_timeout_s=5)
    next(stream)
    always_on.engine.heard.put(said("still listening"))
    assert _wait_for(stream, "utterance")["text"] == "still listening"
    stream.close()


def test_a_transient_failure_does_not_end_the_loop(
    always_on: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("fish_audio_suite_daemon.service._RETRY_S", 0.01)
    stream = always_on.client.events(idle_timeout_s=5)
    next(stream)
    always_on.engine.heard.put(RecognitionError("hiccup"))
    always_on.engine.heard.put(said("recovered"))
    always_on.client.arm()
    error = _wait_for(stream, "error")
    assert error["code"] == "recognition_failed"
    assert _wait_for(stream, "utterance")["text"] == "recovered"
    stream.close()


def test_repeated_failures_back_off_up_to_a_cap(
    always_on: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fish_audio_suite_daemon import service

    waits: list[float] = []

    class RecordingStop(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            if timeout is not None and timeout >= 0.01:
                waits.append(timeout)
            return super().wait(0)

    class Worker(service._Worker):  # pyright: ignore[reportPrivateUsage]
        def __init__(self, *, one_shot: bool, deadline: float | None) -> None:
            super().__init__(one_shot=one_shot, deadline=deadline)
            self.stop = RecordingStop()

    monkeypatch.setattr(service, "_Worker", Worker)
    monkeypatch.setattr(service, "_RETRY_S", 0.01)
    monkeypatch.setattr(service, "_MAX_RETRY_S", 0.04)
    for _ in range(5):
        always_on.engine.heard.put(RecognitionError("hiccup"))
    always_on.engine.heard.put(said("recovered"))
    always_on.engine.heard.put(RecognitionError("again"))
    stream = always_on.client.events(idle_timeout_s=5)
    next(stream)
    always_on.client.arm()
    assert _wait_for(stream, "utterance")["text"] == "recovered"
    eventually(lambda: len(waits) == 6)
    stream.close()
    assert waits == [0.01, 0.02, 0.04, 0.04, 0.04, 0.01]


def test_a_refused_key_ends_the_loop(always_on: Running) -> None:
    stream = always_on.client.events(idle_timeout_s=5)
    next(stream)
    always_on.engine.heard.put(RecognitionError("bad key", fatal=True))
    always_on.client.arm()
    error = _wait_for(stream, "error")
    stream.close()
    assert (error["code"], error["fatal"]) == ("fish_key_rejected", True)
    eventually(lambda: always_on.client.status()["armed"] is False)


def test_a_missing_audio_device_ends_the_loop(always_on: Running) -> None:
    always_on.engine.heard.put(OSError("no mic"))
    always_on.client.arm()
    eventually(lambda: always_on.client.status()["armed"] is False)


def test_shutdown_ends_the_loop_and_the_daemon(always_on: Running) -> None:
    always_on.client.arm()
    assert always_on.client.shutdown() == {"shutting_down": True}
    always_on.thread.join(timeout=3)
    assert not always_on.thread.is_alive()
    assert always_on.engine.closed is True


# -- switching the mode while running -------------------------------------------------------


def test_the_mode_switches_live_and_status_follows(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    assert running.client.set_listen_mode("always-on") == {
        "listen_mode": "always-on",
        "armed": False,
    }
    assert running.client.status()["listen_mode"] == "always-on"
    event = _wait_for(stream, "listen_mode")
    stream.close()
    assert event["listen_mode"] == "always-on"
    # Switching does not arm; arming now starts the always-on loop.
    assert running.client.arm() == {"armed": True, "listen_mode": "always-on"}
    assert running.client.set_listen_mode("always-on") == {
        "listen_mode": "always-on",
        "armed": True,
    }


def test_an_arm_that_races_a_mode_switch_starts_no_stale_worker(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fish_audio_suite_daemon import service

    daemon_service = running.daemon.service

    class Worker(service._Worker):  # pyright: ignore[reportPrivateUsage]
        def __init__(self, *, one_shot: bool, deadline: float | None) -> None:
            super().__init__(one_shot=one_shot, deadline=deadline)
            monkeypatch.setattr(service, "_Worker", service._Worker)  # pyright: ignore[reportPrivateUsage]
            daemon_service.set_listen_mode("always-on")

    monkeypatch.setattr(service, "_Worker", Worker)
    with pytest.raises(DaemonError) as raised:
        running.client.arm()
    assert (raised.value.status, raised.value.code) == (409, "mode_changed")
    assert running.client.status()["armed"] is False
    assert running.client.arm() == {"armed": True, "listen_mode": "always-on"}


def test_an_invalid_mode_is_a_400_and_changes_nothing(running: Running) -> None:
    with pytest.raises(DaemonError) as raised:
        running.client.set_listen_mode("push")
    assert (raised.value.status, raised.value.code) == (400, "bad_request")
    assert running.client.status()["listen_mode"] == "toggle"


def test_switching_to_toggle_stops_the_always_on_loop(always_on: Running) -> None:
    always_on.client.arm()
    eventually(lambda: always_on.engine.state == "listening")
    assert always_on.client.set_listen_mode("toggle") == {"listen_mode": "toggle", "armed": False}
    assert always_on.client.status()["armed"] is False
    always_on.engine.heard.put(said("too late"))
    assert always_on.engine.heard.qsize() == 1
    # The toggle key works from here on.
    assert always_on.client.arm() == {"armed": True, "listen_mode": "toggle"}
