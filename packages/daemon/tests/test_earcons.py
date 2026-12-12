"""Earcons: the tones, the play route, and what a failing speaker does to it."""

from __future__ import annotations

import array
import sys
import threading
import time

import pytest
from daemon_helpers import Running, eventually

from fish_audio_suite_daemon import DaemonError
from fish_audio_suite_daemon.earcons import EARCONS, SAMPLE_RATE, render


@pytest.mark.parametrize("name", sorted(EARCONS))
def test_an_earcon_is_a_short_quiet_clip_that_starts_and_ends_at_silence(name: str) -> None:
    samples = array.array("h")
    samples.frombytes(render(name))
    if sys.byteorder == "big":  # pragma: no cover
        samples.byteswap()
    seconds = len(samples) / SAMPLE_RATE
    assert 0.1 < seconds < 0.5
    assert max(abs(s) for s in samples) < 0.3 * 32768
    assert max(abs(s) for s in samples) > 0.1 * 32768
    assert samples[0] == 0
    assert abs(samples[-1]) < 600


def test_the_four_named_sounds_exist() -> None:
    assert set(EARCONS) == {"ready", "done", "attention", "error"}


def test_play_answers_at_once_and_the_engine_plays_the_tone(running: Running) -> None:
    status, body = running.post("/v1/play", {"sound": "done"})
    assert (status, body) == (202, {"accepted": True})
    played = eventually(lambda: running.engine.played)
    assert played == [(len(render("done")), SAMPLE_RATE)]


def test_the_client_plays_a_sound(running: Running) -> None:
    assert running.client.play("ready") == {"accepted": True}
    eventually(lambda: running.engine.played)


def test_an_unknown_sound_is_a_400_that_names_the_choices(running: Running) -> None:
    with pytest.raises(DaemonError) as caught:
        running.client.play("kazoo")
    assert caught.value.status == 400
    assert "ready" in str(caught.value)
    assert running.engine.played == []


@pytest.mark.parametrize("failure", [OSError("no output device"), RuntimeError("closed")])
def test_a_speaker_failure_is_logged_and_never_reaches_the_caller(
    running: Running, failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    running.engine.play_error = failure
    assert running.client.play("error") == {"accepted": True}
    eventually(lambda: any("earcon" in r.getMessage() for r in caplog.records))
    assert running.client.status()["state"] == "idle"  # still serving


def test_an_earcon_is_dropped_while_a_foreground_call_runs(running: Running) -> None:
    # Else it could take the engine between a converse's speech and its listen.
    gate = threading.Event()
    running.engine.hold_speech = gate
    running.client.speak("A long answer", wait=False)
    eventually(lambda: running.engine.speak_calls)
    assert running.client.play("done") == {"accepted": True}
    time.sleep(0.05)  # time enough for a sound that was not dropped to play
    assert running.engine.played == []
    gate.set()
    # Once the speech is over a sound plays again.
    eventually(lambda: running.client.play("done") and running.engine.played)


def test_an_earcon_publishes_the_speaking_state_and_the_return_to_idle(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.client.play("done")
    states: list[str] = []
    for event in stream:
        if event["type"] == "state":
            states.append(event["state"])
            if event["state"] == "idle":
                break
    stream.close()
    assert states == ["speaking", "idle"]
