"""What the hands-free mod needs from the daemon: long-poll events, streamed speech, mod notes."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
from daemon_helpers import Running, eventually, said

from fish_audio_suite_daemon import DaemonError
from fish_audio_suite_daemon import service as service_module
from fish_audio_suite_daemon.hub import REPLAY, EventHub
from fish_audio_suite_voice import RecognitionError, SpeakResult

# -- the hub's replay window --------------------------------------------------------------


def test_poll_returns_events_after_the_cursor_and_the_latest_seq() -> None:
    hub = EventHub()
    for n in range(3):
        hub.publish("tick", n=n)
    events, seq, lost = hub.poll(1, 0)
    assert [e["n"] for e in events] == [1, 2]
    assert (seq, lost, hub.seq) == (3, 0, 3)


def test_poll_waits_for_the_next_event() -> None:
    hub = EventHub()
    hub.publish("old")
    got: list[Any] = []
    thread = threading.Thread(target=lambda: got.append(hub.poll(1, 5)))
    thread.start()
    time.sleep(0.03)
    hub.publish("new")
    thread.join(timeout=2)
    events, seq, _ = got[0]
    assert ([e["type"] for e in events], seq) == (["new"], 2)


def test_poll_gives_up_empty_after_its_timeout() -> None:
    hub = EventHub()
    assert hub.poll(0, 0.01) == ([], 0, 0)


def test_poll_counts_what_fell_out_of_the_window() -> None:
    hub = EventHub()
    for n in range(REPLAY + 10):
        hub.publish("tick", n=n)
    events, seq, lost = hub.poll(0, 0)
    assert len(events) == REPLAY
    assert (seq, lost) == (REPLAY + 10, 10)


def test_a_cursor_past_the_latest_seq_returns_at_once() -> None:
    hub = EventHub()
    hub.publish("tick")
    started = time.monotonic()
    assert hub.poll(40, 5) == ([], 1, 0)
    assert time.monotonic() - started < 1


def test_closing_the_hub_wakes_a_poll() -> None:
    hub = EventHub()
    got: list[Any] = []
    thread = threading.Thread(target=lambda: got.append(hub.poll(0, 5)))
    thread.start()
    time.sleep(0.03)
    hub.close()
    thread.join(timeout=2)
    assert got == [([], 0, 0)]


# -- /v1/events/poll -----------------------------------------------------------------------


def test_the_poll_route_syncs_a_cursor_then_follows_it(running: Running) -> None:
    start = running.client.poll_events()
    assert start["events"] == []
    running.client.mute(True)
    seen = running.client.poll_events(start["seq"], timeout_s=2)
    assert [e["type"] for e in seen["events"]][:1] == ["muted"]
    assert seen["lost"] == 0
    again = running.client.poll_events(seen["seq"], timeout_s=0.05)
    assert again["events"] == []
    assert again["seq"] == seen["seq"]


@pytest.mark.parametrize(
    "query", ["after=-1", "after=x", "after=1&timeout_s=x", "after=1&timeout_s=-1"]
)
def test_the_poll_route_refuses_bad_numbers(running: Running, query: str) -> None:
    status, body, _ = running.raw("GET", f"/v1/events/poll?{query}")
    assert status == 400
    assert body["error"] == "bad_request"


def test_the_poll_route_needs_the_token_and_a_get(running: Running) -> None:
    assert running.raw("GET", "/v1/events/poll", token=None)[0] == 401
    assert running.raw("POST", "/v1/events/poll", {})[0] == 405


# -- streamed speech -----------------------------------------------------------------------


def test_a_stream_speaks_its_pieces_as_one_speech(running: Running) -> None:
    client = running.client
    assert client.speak_stream(session="s1", stream="t:0", text="One. ") == {
        "accepted": True,
        "active": True,
    }
    client.speak_stream(session="s1", stream="t:0", text="Two.")
    client.speak_stream(session="s1", stream="t:0", end=True)
    eventually(lambda: running.engine.speak_calls == ["One. Two."])
    assert running.engine.stream_pieces == [["One. ", "Two."]]
    assert client.status()["floor"] == "s1"
    eventually(lambda: client.status()["state"] == "idle")


def test_a_piece_for_an_ended_stream_is_dropped_not_reopened(running: Running) -> None:
    client = running.client
    client.speak_stream(session="s1", stream="t:0", text="Hi.", end=True)
    eventually(lambda: running.engine.speak_calls == ["Hi."])
    eventually(lambda: running.daemon.service._ended)
    late = client.speak_stream(session="s1", stream="t:0", text="More.")
    assert late == {"accepted": True, "active": False}
    time.sleep(0.05)
    assert running.engine.speak_calls == ["Hi."]


def test_closing_or_blank_text_on_an_unknown_stream_opens_nothing(running: Running) -> None:
    client = running.client
    assert client.speak_stream(session="s1", stream="x", end=True)["active"] is False
    assert client.speak_stream(session="s1", stream="x", text="  ")["active"] is False
    assert running.engine.speak_calls == []


def test_stop_ends_a_stream_and_later_pieces_do_not_speak(running: Running) -> None:
    client = running.client
    client.speak_stream(session="s1", stream="t:0", text="Long answer, ")
    eventually(lambda: client.status()["state"] == "speaking")
    client.stop()
    eventually(lambda: client.status()["state"] == "idle")
    late = client.speak_stream(session="s1", stream="t:0", text="rest")
    assert late["active"] is False
    assert running.engine.speak_calls == ["Long answer, "]


def test_a_piece_for_a_stopped_stream_is_dropped_before_it_is_retired(running: Running) -> None:
    client = running.client
    running.engine.hold_speech = threading.Event()
    client.speak_stream(session="s1", stream="t:0", text="Hi ")
    service = running.daemon.service
    service._streams["s1", "t:0"].cancelled.set()  # as stop() leaves it, before the retire
    assert client.speak_stream(session="s1", stream="t:0", text="more")["active"] is False
    running.engine.hold_speech.set()


def test_a_piece_after_the_end_of_a_stream_is_dropped_while_it_still_speaks(
    running: Running,
) -> None:
    client = running.client
    running.engine.hold_speech = threading.Event()
    client.speak_stream(session="s1", stream="t:0", text="Hi.", end=True)
    assert client.speak_stream(session="s1", stream="t:0", text="More.")["active"] is False
    running.engine.hold_speech.set()
    eventually(lambda: client.status()["state"] == "idle")
    assert running.engine.speak_calls == ["Hi."]


class _NoStreamThread(threading.Thread):
    """A stream thread that cannot start, as when the process is out of threads."""

    def start(self) -> None:
        if self.name == "daemon-speak-stream":
            raise RuntimeError("can't start new thread")
        super().start()


@pytest.mark.parametrize("busy", [False, True])
def test_a_stream_that_cannot_start_does_not_hold_up_later_streams(
    running: Running, monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    client = running.client
    service = running.daemon.service
    if busy:  # another stream has the turn while the failing one opens
        running.engine.hold_speech = threading.Event()
        client.speak_stream(session="s1", stream="t:0", text="First.", end=True)
        eventually(lambda: running.engine.speak_calls == ["First."])
    with monkeypatch.context() as patch:
        patch.setattr(service_module.threading, "Thread", _NoStreamThread)
        with pytest.raises(RuntimeError):
            service.speak_stream(session="s1", stream="t:1", text="Lost.", end=True)
    if running.engine.hold_speech is not None:
        running.engine.hold_speech.set()
    client.speak_stream(session="s1", stream="t:2", text="Next.", end=True)
    eventually(lambda: running.engine.speak_calls[-1:] == ["Next."])
    assert "Lost." not in running.engine.speak_calls
    eventually(lambda: client.status()["state"] == "idle")
    assert service._streams == {}  # pyright: ignore[reportPrivateUsage]


def test_streams_speak_in_the_order_they_opened(running: Running) -> None:
    client = running.client
    running.engine.hold_speech = threading.Event()
    for n in range(4):
        client.speak_stream(session="s1", stream=f"t:{n}", text=f"Step {n}. ", end=True)
    running.engine.hold_speech.set()
    eventually(lambda: len(running.engine.speak_calls) == 4)
    assert running.engine.speak_calls == [f"Step {n}. " for n in range(4)]


def test_the_words_that_cut_a_stream_off_are_heard_before_the_next_stream_speaks(
    running: Running,
) -> None:
    running.engine.hold_speech = threading.Event()
    running.engine.spoken.put(SpeakResult(False, "Hel", "barge_in"))
    running.engine.heard.put(said("wait"))
    client = running.client
    client.speak_stream(session="s1", stream="t:0", text="Hello there. ", end=True)
    client.speak_stream(session="s1", stream="t:1", text="Next step. ", end=True)
    running.engine.hold_speech.set()
    eventually(lambda: len(running.engine.speak_calls) == 2)
    eventually(lambda: len(_events(running, "speak_done")) == 2)
    (heard,) = _events(running, "utterance")
    second = _events(running, "speak_done")[1]
    assert heard["text"] == "wait"
    assert heard["seq"] < second["seq"]


def test_a_stream_that_goes_quiet_ends_by_itself(running: Running) -> None:
    running.daemon.service._stream_idle_s = 0.05
    running.client.speak_stream(session="s1", stream="t:0", text="Hello ")
    eventually(lambda: running.engine.speak_calls == ["Hello "])


def test_too_many_streams_are_refused(running: Running) -> None:
    client = running.client
    running.engine.hold_speech = threading.Event()
    for n in range(8):
        client.speak_stream(session=f"s{n}", stream="t", text="x ")
    with pytest.raises(DaemonError) as caught:
        client.speak_stream(session="s9", stream="t", text="x ")
    assert (caught.value.status, caught.value.code) == (429, "too_many_streams")
    running.engine.hold_speech.set()


@pytest.mark.parametrize(
    "body",
    [
        {"session": "", "stream": "a", "text": "x"},
        {"session": "s", "stream": " ", "text": "x"},
        {"session": "s", "stream": "a" * 201, "text": "x"},
        {"stream": "a", "text": "x"},
        {"session": "s", "text": "x"},
        {"session": "s", "stream": "a", "text": 3},
        {"session": "s", "stream": "a", "end": "yes"},
    ],
)
def test_the_stream_route_refuses_bad_fields(running: Running, body: dict[str, Any]) -> None:
    status, reply, _ = running.raw("POST", "/v1/speak/stream", body)
    assert status == 400
    assert reply["error"] == "bad_request"


def test_a_failing_stream_ends_and_is_remembered(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "", error="Fish refused the request"))
    running.client.speak_stream(session="s1", stream="t:0", text="Hi.", end=True)
    done = eventually(
        lambda: next(
            (
                e
                for e in running.client.poll_events(0, timeout_s=0.1)["events"]
                if e["type"] == "speak_done"
            ),
            None,
        )
    )
    assert done["error"] == "Fish refused the request"
    assert done["session"] == "s1"


# -- mod notes -----------------------------------------------------------------------------


def test_a_mod_note_shows_in_status_and_can_be_withdrawn(running: Running) -> None:
    client = running.client
    assert client.status()["mods"] == []
    assert client.set_mod("s1", attached=True) == {"attached": True, "speak_mode": "all"}
    assert client.status()["mods"] == ["s1"]
    client.set_mod("s1", attached=False)
    assert client.status()["mods"] == []


def test_a_mod_note_expires_unless_repeated(make_daemon: Any) -> None:
    running: Running = make_daemon()
    now = [0.0]
    running.daemon.service._clock = lambda: now[0]
    running.client.set_mod("s1", attached=True)
    now[0] = service_module.MOD_TTL_S - 1
    assert running.client.status()["mods"] == ["s1"]
    now[0] = service_module.MOD_TTL_S + 1
    assert running.client.status()["mods"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"session": "s", "attached": True, "speak_mode": "loud"},
        {"session": "s", "attached": True, "speak_mode": ""},
        {"session": "s"},
        {"session": " ", "attached": True},
        {"attached": True},
    ],
)
def test_the_mod_route_refuses_bad_fields(running: Running, body: dict[str, Any]) -> None:
    assert running.raw("POST", "/v1/mod", body)[0] == 400


def test_the_mcp_speak_stays_quiet_for_a_mod_that_speaks_all(running: Running) -> None:
    client = running.client
    client.set_mod("s1", attached=True, speak_mode="all")
    skipped = client.speak("Hello", session="s1", wait=False, unless_mod=True)
    assert skipped == {"accepted": True, "skipped": True}
    waited = client.speak("Hello", session="s1", unless_mod=True)
    assert waited["skipped"] is True
    assert running.engine.speak_calls == []
    # another session, or a call that does not ask, still speaks
    client.speak("Hello", session="s2", unless_mod=True)
    client.speak("Hello", session="s1")
    assert running.engine.speak_calls == ["Hello", "Hello"]


def test_the_mcp_speak_still_speaks_when_the_mod_does_not_speak_all(running: Running) -> None:
    client = running.client
    client.set_mod("s1", attached=True, speak_mode="final")
    client.speak("Hello", session="s1", unless_mod=True)
    assert running.engine.speak_calls == ["Hello"]


def test_the_end_of_turn_reading_is_left_to_a_mod_that_speaks_all(running: Running) -> None:
    client = running.client
    client.set_mod("s1", attached=True, speak_mode="all")
    assert client.speak("Answer", session="s1", final=True)["skipped"] is True
    client.set_mod("s1", attached=True, speak_mode="final")
    assert "skipped" not in client.speak("Answer", session="s1", final=True)
    assert running.engine.speak_calls == ["Answer"]


def test_a_final_speech_left_to_the_mod_still_ends_the_turn(running: Running) -> None:
    client = running.client
    client.set_mod("s1", attached=True, speak_mode="all")
    client.speak_stream(session="s1", stream="t:0", text="Hi.", end=True)
    eventually(lambda: client.status()["state"] == "idle")
    assert client.speak("Answer", session="s1", final=True)["skipped"] is True
    client.set_mod("s1", attached=False)
    # The next turn spoke nothing, so its final speech is read.
    assert "skipped" not in client.speak("Next", session="s1", final=True)
    assert running.engine.speak_calls[-1] == "Next"


def test_a_stream_counts_as_speaking_this_turn(running: Running) -> None:
    client = running.client
    client.speak_stream(session="s1", stream="t:0", text="Hi.", end=True)
    eventually(lambda: running.engine.speak_calls == ["Hi."])
    assert client.speak("Answer", session="s1", final=True)["skipped"] is True


def test_a_stream_that_nobody_heard_does_not_skip_the_final_speech(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "", error="Fish refused the request"))
    client = running.client
    client.speak_stream(session="s1", stream="t:0", text="Hi.", end=True)
    eventually(lambda: client.status()["state"] == "idle")
    eventually(lambda: "s1" not in running.daemon.service._spoke)  # pyright: ignore[reportPrivateUsage]
    assert "skipped" not in client.speak("Answer", session="s1", final=True)


# -- talking over a streamed speech ---------------------------------------------------------


def _events(running: Running, type_: str) -> list[dict[str, Any]]:
    return [e for e in running.client.poll_events(0, timeout_s=0)["events"] if e["type"] == type_]


def test_words_that_cut_a_stream_off_become_an_utterance_for_its_session(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "Hel", "barge_in"))
    running.engine.heard.put(said("no, wait"))
    running.client.speak_stream(session="s1", stream="t:0", text="Hello there. ", end=True)
    (heard,) = eventually(lambda: _events(running, "utterance"))
    assert (heard["text"], heard["session"], heard["barge_in"]) == ("no, wait", "s1", True)
    assert _events(running, "barge_in")[0]["session"] == "s1"
    # the rest of that stream is not spoken
    late = running.client.speak_stream(session="s1", stream="t:0", text="more")
    assert late["active"] is False


def test_a_barge_in_with_nothing_recognised_resumes_the_reply(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "Hello there.", "barge_in"))
    running.engine.heard.put(None)
    running.client.speak_stream(
        session="s1", stream="t:0", text="Hello there. Next part. ", end=True
    )
    eventually(lambda: running.engine.speak_calls == ["Hello there. Next part. ", "Next part. "])
    assert _events(running, "utterance") == []
    assert _events(running, "resumed")[0]["session"] == "s1"


def test_a_resumed_reply_goes_on_with_what_the_stream_sends_next(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "One.", "barge_in"))
    running.engine.heard.put(said("mm-hmm"))
    running.daemon.service._stream_idle_s = 1.0  # the fake engine reads a stream to its end
    running.engine.hold_speech = threading.Event()
    client = running.client
    client.speak_stream(session="s1", stream="t:0", text="One. This part was cut off. ")
    eventually(lambda: running.engine.speak_calls)
    running.engine.hold_speech.set()
    eventually(lambda: _events(running, "resumed"))
    assert client.speak_stream(session="s1", stream="t:0", text="Three. ", end=True)["active"]
    eventually(lambda: running.engine.speak_calls[-1:] == ["This part was cut off. Three. "])
    assert _events(running, "utterance") == []


def test_a_failed_listen_after_a_barge_in_resumes_the_reply(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "Hi.", "barge_in"))
    running.engine.heard.put(RecognitionError("down"))
    running.client.speak_stream(
        session="s1", stream="t:0", text="Hi. This part was cut off. ", end=True
    )
    eventually(lambda: running.engine.speak_calls[-1:] == ["This part was cut off. "])
    assert _events(running, "utterance") == []


def test_a_stop_during_the_interruption_does_not_resume(running: Running) -> None:
    running.engine.spoken.put(SpeakResult(False, "Hi.", "barge_in"))
    running.client.speak_stream(session="s1", stream="t:0", text="Hi. There. ", end=True)
    eventually(lambda: running.engine.listen_calls)
    running.client.stop(session="s1")
    eventually(lambda: running.client.status()["state"] == "idle")
    assert running.engine.speak_calls == ["Hi. There. "]


def test_the_fake_engine_raises_what_a_failing_stream_raised(running: Running) -> None:
    def pieces() -> Iterator[str]:
        yield "Hi. "
        raise ValueError("the pieces broke")

    with pytest.raises(ValueError, match="the pieces broke"):
        running.engine.speak(pieces())


def test_a_reply_cut_off_again_and_again_with_no_words_ends(running: Running) -> None:
    for _ in range(4):  # the speaker's own echo, say, trips the barge-in every time
        running.engine.spoken.put(SpeakResult(False, "", "barge_in"))
        running.engine.heard.put(None)
    running.client.speak_stream(session="s1", stream="t:0", text="Hello there. ", end=True)
    eventually(lambda: len(_events(running, "resumed")) == 2)
    eventually(lambda: running.daemon.service.status()["state"] == "idle")
    assert len(running.engine.speak_calls) == 3  # the reply, then two resumes, no more
