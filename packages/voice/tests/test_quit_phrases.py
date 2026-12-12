from __future__ import annotations

import pytest

from fish_audio_suite_kit import scrub_asr
from fish_audio_suite_voice.asr.outcome import DEFAULT_QUIT_PHRASES, is_quit_utterance


def test_quit_utterance() -> None:
    assert is_quit_utterance("bye")
    assert is_quit_utterance("Goodbye!")
    assert is_quit_utterance("bye bye")
    assert is_quit_utterance("Bye bye!")
    assert is_quit_utterance("bye-bye")
    assert is_quit_utterance("good-bye")
    assert not is_quit_utterance("don't stop now")
    assert not is_quit_utterance("please stop talking about the door")
    assert not is_quit_utterance("I said bye to a friend")


def test_the_arabic_question_mark_does_not_hide_a_quit() -> None:
    assert is_quit_utterance("bye؟")


def test_invisible_characters_do_not_hide_a_quit() -> None:
    assert is_quit_utterance(scrub_asr("bye\u200b"))
    assert not is_quit_utterance(scrub_asr("hello there friend"))


@pytest.mark.parametrize("word", ["stop", "please stop", "stop now", "Stop, please."])
def test_stop_does_not_quit_the_session_by_default(word: str) -> None:
    assert not is_quit_utterance(word)


def test_quit_phrases_are_caller_supplied() -> None:
    assert is_quit_utterance("Stop.", phrases={"stop"})
    assert is_quit_utterance("stop", phrases={"Stop!"})
    assert not is_quit_utterance("bye", phrases={"stop"})
    assert "stop" not in DEFAULT_QUIT_PHRASES


def test_a_blank_transcript_is_not_a_quit() -> None:
    assert not is_quit_utterance("")
    assert not is_quit_utterance("  ", phrases={""})
