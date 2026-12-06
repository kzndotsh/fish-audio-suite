"""Judging a transcript: echoes, quit words, backchannels and stale copies, and saying why."""

from __future__ import annotations

import threading

from fish_audio_suite_voice.asr.outcome import Circumstances, classify_transcript, heard_line
from fish_audio_suite_voice.asr.result import Transcript
from fish_audio_suite_voice.session.events import EVENTS, Dropped, Event, Heard


def test_classify_transcript_drops_echoes_and_keeps_a_real_line() -> None:
    assert classify_transcript("yeah", "") == "backchannel"
    assert classify_transcript("thanks for watching", "") == "hallucination"
    assert classify_transcript("goodbye", "") == "quit"
    assert classify_transcript("hello there", "hello there") == "repeat"
    assert classify_transcript("hello there.", "hello there") == "repeat"
    assert classify_transcript("Hello There!", "hello there") == "repeat"
    assert classify_transcript("bye.", "bye") == "quit"
    assert classify_transcript("I said hello there", "hello there") == "ok"
    assert classify_transcript("hello there", "earlier") == "ok"


def test_a_lone_yeah_answers_on_its_own_turn_but_not_over_a_reply() -> None:
    # Said over the reply, "yeah" means "go on". On its own turn it answers.
    assert classify_transcript("Yeah.", "", over_reply=True) == "backchannel"
    assert classify_transcript("Yeah.", "", over_reply=False) == "ok"
    assert classify_transcript("uh-huh", "", over_reply=False) == "ok"
    # A hesitation is never an answer.
    assert classify_transcript("Um.", "", over_reply=False) == "filler"
    assert classify_transcript("hmm", "", over_reply=False) == "filler"


def test_a_deliberate_repeat_is_kept_but_a_stale_copy_is_dropped() -> None:
    assert classify_transcript("no", "no", stale=False) == "ok"
    assert classify_transcript("No.", "no", stale=False) == "ok"
    assert classify_transcript("no", "no", stale=True) == "repeat"
    assert classify_transcript("no", "yes", stale=True) == "ok"


def test_a_dropped_line_says_why_and_an_answered_one_does_not() -> None:
    seen: list[Event] = []
    stop = EVENTS.subscribe(seen.append)
    try:
        # Words heard while no turn was open count as said over the reply.
        at = Circumstances("", None, opened=0.0, ended=10.0, repeat_window_s=1.0, unread=True)
        quit_flag = threading.Event()
        assert heard_line(Transcript("Mm-hmm."), at, quit_requested=quit_flag).kind == "noise"
        answered = heard_line(Transcript("What time is it?"), at, quit_requested=quit_flag)
        assert answered.kind == "line"
    finally:
        stop()
    assert [e for e in seen if isinstance(e, Dropped)] == [Dropped("backchannel", len("Mm-hmm."))]
    assert [e.text for e in seen if isinstance(e, Heard)] == ["What time is it?"]
