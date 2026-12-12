"""Speak, listen and converse: how engine results and failures map onto the API."""

from __future__ import annotations

import contextlib
import threading
from typing import Any

import pytest
from daemon_helpers import Running, eventually, said

from fish_audio_suite_daemon import DaemonError
from fish_audio_suite_daemon import service as service_module
from fish_audio_suite_voice import RecognitionError, SpeakResult


def test_speak_returns_the_speak_result(running: Running) -> None:
    result = running.client.speak("Hello there", session="repo-a")
    assert result == {
        "completed": True,
        "heard": "Hello there",
        "interrupted_by": None,
        "error": None,
    }
    assert running.engine.speak_calls == ["Hello there"]


def test_speak_reports_a_barge_in_and_what_was_heard(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "Hello", "barge_in"))
    result = running.client.speak("Hello there")
    assert result["completed"] is False
    assert result["heard"] == "Hello"
    assert result["interrupted_by"] == "barge_in"


def test_speak_reports_a_speech_error_in_the_result(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "", error="Fish refused the request"))
    assert running.client.speak("x")["error"] == "Fish refused the request"


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (OSError("no speaker"), 503, "audio_unavailable"),
        (RuntimeError("the voice engine is closed"), 503, "engine_closed"),
    ],
)
def test_an_engine_failure_while_speaking_is_a_json_error(
    running: Running, failure: Exception, status: int, code: str
) -> None:
    running.engine.spoken.put(failure)
    with pytest.raises(DaemonError) as raised:
        running.client.speak("x")
    assert (raised.value.status, raised.value.code, raised.value.fatal) == (status, code, False)


def test_speak_without_waiting_answers_202_and_reports_an_event(running: Running) -> None:
    gate = threading.Event()
    running.engine.hold_speech = gate
    stream = running.client.events(idle_timeout_s=5)
    assert next(stream)["type"] == "hello"
    status, body, _ = running.raw("POST", "/v1/speak", {"text": "later", "wait": False})
    assert (status, body) == (202, {"accepted": True})
    eventually(lambda: running.daemon.service.status()["state"] == "speaking")
    gate.set()
    done = next(e for e in stream if e["type"] == "speak_done")
    stream.close()
    assert done["completed"] is True
    assert done["heard"] == "later"


def test_speak_done_names_the_session_that_spoke_even_after_the_floor_moved(
    running: Running,
) -> None:
    gate = threading.Event()
    running.engine.hold_speech = gate
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.client.speak("from a", session="repo-a", wait=False)
    running.client.claim_floor("repo-b")
    gate.set()
    done = next(e for e in stream if e["type"] == "speak_done")
    stream.close()
    assert done["session"] == "repo-a"


def test_a_background_speech_failure_is_an_error_event(running: Running) -> None:
    running.engine.spoken.put(OSError("no speaker"))
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.client.speak("x", wait=False)
    failed = next(e for e in stream if e["type"] == "error")
    stream.close()
    assert failed["code"] == "audio_unavailable"


def test_a_barge_in_is_an_event(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "so far", "barge_in"))
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.client.speak("a long reply")
    barge = next(e for e in stream if e["type"] == "barge_in")
    stream.close()
    assert barge["heard"] == "so far"


def test_listen_returns_text_and_duration(running: Running) -> None:
    running.engine.heard.put(said("run the tests", 2.25))
    result = running.client.listen(timeout_s=3)
    assert result == {"text": "run the tests", "duration_s": 2.25}
    assert running.engine.listen_calls == [3.0]


def test_listen_with_nothing_heard_is_null_text(running: Running) -> None:
    assert running.client.listen(timeout_s=0.02) == {"text": None}


def test_a_recognition_error_is_a_502_that_is_not_fatal(running: Running) -> None:
    running.engine.heard.put(RecognitionError("Fish is down"))
    status, body, _ = running.raw("POST", "/v1/listen", {})
    assert status == 502
    assert body == {"error": "recognition_failed", "message": "Fish is down", "fatal": False}


def test_a_refused_api_key_is_a_fatal_502(running: Running) -> None:
    running.engine.heard.put(RecognitionError("Fish refused the key", fatal=True))
    with pytest.raises(DaemonError) as raised:
        running.client.listen()
    assert (raised.value.status, raised.value.code, raised.value.fatal) == (
        502,
        "fish_key_rejected",
        True,
    )


def test_a_missing_audio_device_while_listening_is_a_503(running: Running) -> None:
    running.engine.heard.put(OSError("no mic"))
    with pytest.raises(DaemonError) as raised:
        running.client.listen()
    assert (raised.value.status, raised.value.code) == (503, "audio_unavailable")


def test_converse_speaks_then_listens(running: Running) -> None:
    running.engine.heard.put(said("yes please"))
    result = running.client.converse("Shall I continue?", session="repo-a", timeout_s=5)
    assert result["speak"]["completed"] is True
    assert result["listen"] == {"text": "yes please", "duration_s": 1.5}
    assert running.engine.speak_calls == ["Shall I continue?"]
    assert running.engine.listen_calls == [5.0]


def test_converse_listens_after_a_barge_in(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "Shall", "barge_in"))
    running.engine.heard.put(said("stop, do it differently"))
    result = running.client.converse("Shall I continue?")
    assert result["speak"]["interrupted_by"] == "barge_in"
    assert result["listen"]["text"] == "stop, do it differently"


def test_converse_without_listening_only_speaks(running: Running) -> None:
    result = running.client.converse("Done.", listen=False)
    assert result["listen"] is None
    assert running.engine.listen_calls == []


def test_converse_does_not_listen_after_a_stop_or_a_speech_error(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "", "stop"))
    assert running.client.converse("one")["listen"] is None
    running.engine.spoken.put(SpeakResult(False, "", error="boom"))
    assert running.client.converse("two")["listen"] is None
    assert running.engine.listen_calls == []


def test_converse_needs_text(running: Running) -> None:
    status, _ = running.post("/v1/converse", {"text": " "})
    assert status == 400


def test_stop_ends_a_listen_in_progress(running: Running) -> None:
    results: list[Any] = []
    thread = threading.Thread(target=lambda: results.append(running.client.listen()))
    thread.start()
    eventually(lambda: running.engine.state == "listening")
    assert running.client.stop() == {"stopped": True}
    thread.join(timeout=3)
    assert results == [{"text": None}]
    assert running.engine.stops >= 1


def test_stop_ends_speech(running: Running) -> None:
    running.engine.hold_speech = threading.Event()
    results: list[Any] = []
    thread = threading.Thread(target=lambda: results.append(running.client.speak("a long one")))
    thread.start()
    eventually(lambda: running.engine.state == "speaking")
    running.client.stop()
    thread.join(timeout=3)
    assert results[0]["interrupted_by"] == "stop"
    assert results[0]["completed"] is False


def test_set_voice_changes_the_engine_voice(running: Running) -> None:
    assert running.client.set_voice(" voice-2 ") == {"voice_id": "voice-2"}
    assert running.engine.voice_id == "voice-2"
    assert running.client.status()["voice_id"] == "voice-2"


def test_a_failed_listen_is_not_a_failure_of_the_next_one(running: Running) -> None:
    running.engine.heard.put(RecognitionError("flaky"))
    with pytest.raises(DaemonError):
        running.client.listen()
    running.engine.heard.put(said("again"))
    assert running.client.listen()["text"] == "again"


# -- the final speech: the plugin's Stop hook in speak_mode "final" ---------------------------


def test_a_final_speech_is_spoken_when_the_session_has_not_spoken(running: Running) -> None:
    result = running.client.speak("All done.", session="repo-a", final=True)
    assert "skipped" not in result
    assert running.engine.speak_calls == ["All done."]


def test_a_final_speech_is_skipped_once_after_the_session_spoke_or_conversed(
    running: Running,
) -> None:
    running.client.converse("Which file?", session="repo-a", listen=False)
    skipped = running.client.speak("Which file?", session="repo-a", final=True)
    assert skipped["skipped"] is True
    assert skipped["completed"] is True
    # The next turn starts afresh, and another session's speech does not count.
    running.client.speak("Running the tests.", session="repo-b", wait=True)
    running.client.speak("Fixed it.", session="repo-a", final=True)
    running.client.speak("Tests green.", session="repo-a")
    no_wait = running.client.speak("Tests green.", session="repo-a", wait=False, final=True)
    assert no_wait == {"accepted": True, "skipped": True}
    assert running.engine.speak_calls == [
        "Which file?",
        "Running the tests.",
        "Fixed it.",
        "Tests green.",
    ]


def test_a_stop_forgets_who_spoke_since_an_interrupted_turn_has_no_stop_hook(
    running: Running,
) -> None:
    running.client.speak("Looking.", session="repo-a")
    running.client.stop()
    running.client.speak("Here it is.", session="repo-a", final=True)
    assert running.engine.speak_calls == ["Looking.", "Here it is."]


def test_a_final_speech_without_a_session_is_always_spoken(running: Running) -> None:
    running.client.speak("One.")
    running.client.speak("Two.", final=True)
    assert running.engine.speak_calls == ["One.", "Two."]


def test_the_memory_of_who_spoke_is_bounded(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_module, "_MAX_SPOKE", 2)
    for name in ("a", "b", "c"):
        running.client.speak("Hi.", session=name)
    assert running.client.speak("Bye.", session="a", final=True).get("skipped") is None
    assert running.client.speak("Bye.", session="c", final=True)["skipped"] is True


def test_final_must_be_a_flag(running: Running) -> None:
    status, body = running.post("/v1/speak", {"text": "Hi", "final": "yes"})
    assert status == 400
    assert "final" in body["message"]


@pytest.mark.parametrize(
    "outcome",
    [
        SpeakResult(False, "", error="Fish refused the request"),
        OSError("no speaker"),
    ],
)
def test_a_speech_that_nobody_heard_does_not_skip_the_final_speech(
    running: Running, outcome: SpeakResult | Exception
) -> None:
    running.engine.spoken.put(outcome)
    with contextlib.suppress(DaemonError):
        running.client.speak("Looking.", session="repo-a")
    result = running.client.speak("Here it is.", session="repo-a", final=True)
    assert "skipped" not in result
    assert running.engine.speak_calls[-1] == "Here it is."


def test_a_converse_whose_speech_failed_does_not_skip_the_final_speech(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "", error="Fish refused the request"))
    running.client.converse("Which file?", session="repo-a")
    result = running.client.speak("Here it is.", session="repo-a", final=True)
    assert "skipped" not in result


def test_a_background_speech_that_failed_does_not_skip_the_final_speech(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "", error="Fish refused the request"))
    running.client.speak("Looking.", session="repo-a", wait=False)
    eventually(lambda: running.daemon.service.status()["state"] == "idle")
    eventually(lambda: "repo-a" not in running.daemon.service._spoke)  # pyright: ignore[reportPrivateUsage]
    result = running.client.speak("Here it is.", session="repo-a", final=True)
    assert "skipped" not in result
